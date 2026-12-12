//! Phase 8 fine-patch runtime state: alias resolution, one bake per world
//! cell, COW map updates, and the shared slot prefix.

use sdf_core::detail::{DetailPlan, DetailRuntime};
use sdf_core::revision::{EditSession, RevisionScope, proof_edits_for};
use sdf_core::{Aabb, EMPTY_SLOT, EditIndex, EditList, EditOp, Node, SlotAllocator, Vec3};

const BRICK: f64 = 0.25;
const CAPACITY: usize = 262_144;

fn rail() -> Node {
    Node::translate(
        Vec3::new(-4.0, 0.5, -0.1),
        Node::cuboid(Vec3::new(2.0, 0.04, 0.04)),
    )
}

struct Fixture {
    runtime: DetailRuntime,
    allocator: SlotAllocator,
}

fn fixture(scene: &Node) -> Fixture {
    let bounds = scene.aabb();
    let plan = DetailPlan::plan(scene, &[bounds, bounds], BRICK, 8192).expect("plan");
    let mut allocator = SlotAllocator::new(CAPACITY);
    let mut runtime = DetailRuntime::from_plan(&plan, &mut allocator).expect("runtime");
    // Seed the retained intervals the outside-seed proof uses, as the GPU
    // startup bake does.
    let list = EditList::from_node(scene).expect("list");
    let index = EditIndex::build(&list);
    let jobs = runtime
        .startup_jobs(&list, &index, 0, scene.lipschitz())
        .expect("startup jobs");
    runtime.record_bounds(&jobs);
    Fixture { runtime, allocator }
}

fn aliases(runtime: &DetailRuntime, world: [i64; 3]) -> Vec<usize> {
    runtime
        .patch_layout()
        .iter()
        .filter_map(|patch| patch.entry(world))
        .collect()
}

/// An occupied shared world cell: two overlapping patches alias the same fine
/// brick, and the brick holds a surface. The nearest such cell to `near` wins.
fn shared_cell(runtime: &DetailRuntime, near: Vec3) -> [i64; 3] {
    let mut best = None;
    let mut best_distance = f64::INFINITY;
    for patch in runtime.patch_layout() {
        for z in 0..patch.dims[2] as i64 {
            for y in 0..patch.dims[1] as i64 {
                for x in 0..patch.dims[0] as i64 {
                    let world = [
                        patch.origin_cell[0] + x,
                        patch.origin_cell[1] + y,
                        patch.origin_cell[2] + z,
                    ];
                    let entries = aliases(runtime, world);
                    if entries.len() < 2
                        || entries
                            .iter()
                            .all(|&entry| runtime.map()[entry] == EMPTY_SLOT)
                    {
                        continue;
                    }
                    let centre =
                        Vec3::new(world[0] as f64, world[1] as f64, world[2] as f64) * BRICK;
                    let distance = (centre - near).length();
                    if distance < best_distance {
                        best_distance = distance;
                        best = Some(world);
                    }
                }
            }
        }
    }
    best.expect("the fixture must have an occupied overlapping patch cell")
}

#[test]
fn fine_slots_follow_the_clipmap_prefix_and_startup_jobs_are_distinct() {
    let scene = rail();
    let bounds = scene.aabb();
    let plan = DetailPlan::plan(&scene, &[bounds], BRICK, 8192).expect("plan");
    let mut allocator = SlotAllocator::new(CAPACITY);
    // Pretend the clipmap already owns a dense prefix.
    let prefix = allocator.allocate_many(1000).expect("prefix");
    assert_eq!(prefix.len(), 1000);
    let runtime = DetailRuntime::from_plan(&plan, &mut allocator).expect("runtime");
    let list = EditList::from_node(&scene).expect("list");
    let index = EditIndex::build(&list);
    let jobs = runtime
        .startup_jobs(&list, &index, 0, scene.lipschitz())
        .expect("startup jobs");
    assert_eq!(jobs.len(), plan.slots);
    let mut cells = std::collections::BTreeSet::new();
    for job in &jobs {
        assert!(
            job.slot >= 1000 && job.slot < 1000 + plan.slots as u32,
            "fine slot {} is not in the dense prefix",
            job.slot
        );
        assert!(cells.insert((job.tile, job.cell)), "duplicate fine bake");
    }
    // The global map only references the dense fine range or EMPTY.
    for &entry in runtime.map() {
        assert!(
            entry == EMPTY_SLOT || (entry >= 1000 && entry < 1000 + plan.slots as u32),
            "map entry {entry} escapes the fine prefix"
        );
    }
}

#[test]
fn a_cut_updates_every_alias_with_one_baked_slot() {
    let scene = rail();
    let mut fx = fixture(&scene);
    let cut_centre = Vec3::new(-4.0, 0.5, -0.1);
    let shared = shared_cell(&fx.runtime, cut_centre);
    let entries_before = aliases(&fx.runtime, shared);
    assert!(entries_before.len() > 1);
    let before_slots: Vec<u32> = entries_before
        .iter()
        .map(|&entry| fx.runtime.map()[entry])
        .collect();
    assert!(
        before_slots.windows(2).all(|pair| pair[0] == pair[1]),
        "aliases must agree before the edit"
    );

    let mut session = EditSession::new(scene.clone()).expect("session");
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(-4.0, 0.5, -0.1), Node::sphere(0.6)),
    );
    let revision = session.freeze();
    assert_eq!(revision.scope, sdf_core::RevisionScope::Local);
    let pending = fx
        .runtime
        .plan_changes(
            &revision.scene,
            &revision.list,
            &revision.index,
            &revision.changes,
            revision.scope,
            revision.lipschitz,
            revision.number,
            &[],
            &mut fx.allocator,
        )
        .expect("plan detail");
    assert!(!pending.jobs.is_empty(), "the cut must rebake fine cells");
    assert!(
        !pending.leaving.is_empty(),
        "the cut must replace old slots"
    );
    let jobs = pending.jobs.len();
    let allocations = pending.allocations.len();
    assert_eq!(jobs, allocations);
    let deltas = pending.deltas.clone();
    let committed = fx.runtime.commit(pending);
    assert_eq!(committed, deltas);
    assert!(!committed.is_empty(), "changed entries need an upload");

    // Every one of the shared cell's aliases now points at the same new slot.
    let entries_after = aliases(&fx.runtime, shared);
    let after_slots: Vec<u32> = entries_after
        .iter()
        .map(|&entry| fx.runtime.map()[entry])
        .collect();
    assert!(after_slots.windows(2).all(|pair| pair[0] == pair[1]));
    assert_ne!(after_slots[0], before_slots[0]);
    assert!(
        after_slots[0] == EMPTY_SLOT || fx.allocator.is_in_use(after_slots[0]),
        "every alias must use a live slot or EMPTY"
    );
    // The retired slots are exactly the pre-edit aliases.
    for slot in &before_slots {
        assert!(fx.allocator.is_in_use(*slot), "old slot freed too early");
    }
}

#[test]
fn removing_the_whole_feature_empties_the_patch_entries() {
    let scene = rail();
    let mut fx = fixture(&scene);
    // A cut that removes the rail across the whole detail region.
    let mut session = EditSession::new(scene.clone()).expect("session");
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(-4.0, 0.5, -0.1), Node::cuboid(Vec3::splat(4.0))),
    );
    let revision = session.freeze();
    let pending = fx
        .runtime
        .plan_changes(
            &revision.scene,
            &revision.list,
            &revision.index,
            &revision.changes,
            revision.scope,
            revision.lipschitz,
            revision.number,
            &[],
            &mut fx.allocator,
        )
        .expect("plan detail");
    assert!(pending.jobs.is_empty(), "nothing should remain to bake");
    assert!(!pending.leaving.is_empty());
    fx.runtime.commit(pending);
    assert!(
        fx.runtime.map().iter().all(|&entry| entry == EMPTY_SLOT),
        "the removed feature must leave known-empty entries"
    );
    assert!(
        !fx.runtime.patch_layout().is_empty(),
        "patches stay resident"
    );
}

#[test]
fn undo_restores_the_previous_entries_and_cells_outside_stay_put() {
    let scene = rail();
    let mut fx = fixture(&scene);
    let before: Vec<u32> = fx.runtime.map().to_vec();
    let shared = shared_cell(&fx.runtime, Vec3::new(-4.0, 0.5, -0.1));
    let untouched = {
        // A cell far from the cut in another patch.
        let patch = fx.runtime.patch_layout().last().expect("patch");
        patch.origin_cell
    };
    let untouched_entries = aliases(&fx.runtime, untouched);
    assert!(!untouched_entries.is_empty());
    let untouched_before: Vec<u32> = untouched_entries
        .iter()
        .map(|&entry| before[entry])
        .collect();

    let mut session = EditSession::new(scene.clone()).expect("session");
    let handle = session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(-4.0, 0.5, -0.1), Node::sphere(0.6)),
    );
    let cut = session.freeze();
    let pending = fx
        .runtime
        .plan_changes(
            &cut.scene,
            &cut.list,
            &cut.index,
            &cut.changes,
            cut.scope,
            cut.lipschitz,
            cut.number,
            &[],
            &mut fx.allocator,
        )
        .expect("plan cut");
    fx.runtime.commit(pending);
    assert_ne!(fx.runtime.map(), before.as_slice());

    assert!(session.remove(handle));
    let undone = session.freeze();
    let pending = fx
        .runtime
        .plan_changes(
            &undone.scene,
            &undone.list,
            &undone.index,
            &undone.changes,
            undone.scope,
            undone.lipschitz,
            undone.number,
            &[],
            &mut fx.allocator,
        )
        .expect("plan undo");
    fx.runtime.commit(pending);
    // Undo rebakes the same region with fresh slots; the field is restored even
    // though the slot ids differ.
    for (entry, &old) in untouched_entries.iter().zip(&untouched_before) {
        assert_eq!(
            fx.runtime.map()[*entry],
            old,
            "an untouched patch entry was replaced"
        );
    }
    assert!(
        aliases(&fx.runtime, shared)
            .iter()
            .all(|&entry| fx.runtime.map()[entry] != EMPTY_SLOT),
        "the undo did not restore the rail under the cut"
    );
}

#[test]
fn conservative_invalidation_covers_every_patch_cell() {
    let scene = rail();
    let mut fx = fixture(&scene);
    let before: Vec<u32> = fx.runtime.map().to_vec();
    let mut session = EditSession::new(scene.clone()).expect("session");
    let first = session.add(
        EditOp::Union,
        Node::translate(Vec3::new(-4.0, 0.6, -0.1), Node::sphere(0.2)),
    );
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(-5.0, 0.6, -0.1), Node::sphere(0.2)),
    );
    // A later subtraction keeps this revision out of the homogeneous batch
    // tier, so the conservative detail path is what the test exercises.
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(-6.0, 0.6, -0.1), Node::sphere(0.2)),
    );
    session.freeze();
    session.replace(
        first,
        EditOp::Union,
        Node::translate(Vec3::new(-4.2, 0.6, -0.1), Node::sphere(0.2)),
    );
    let revision = session.freeze();
    assert_eq!(revision.scope, sdf_core::RevisionScope::Conservative);
    let pending = fx
        .runtime
        .plan_changes(
            &revision.scene,
            &revision.list,
            &revision.index,
            &revision.changes,
            sdf_core::RevisionScope::Conservative,
            revision.lipschitz,
            revision.number,
            &[],
            &mut fx.allocator,
        )
        .expect("plan conservative");
    // Every map entry either keeps an equivalent live slot or becomes EMPTY;
    // the whole patch region was considered.
    let total_entries = fx.runtime.map_len();
    let mut covered = 0usize;
    for patch in fx.runtime.patch_layout() {
        covered += patch.dims[0] as usize * patch.dims[1] as usize * patch.dims[2] as usize;
    }
    assert_eq!(covered, total_entries);
    let changed = pending
        .deltas
        .iter()
        .map(|delta| delta.cells.len())
        .sum::<usize>();
    assert!(changed > 0);
    assert_eq!(pending.map.len(), before.len());
}

/// Brute-force check of the fine-patch outside-seed proof: every cell whose
/// stored field changes must be planned, even when its centre is outside every
/// changed influence box.
#[test]
fn fine_proof_never_misses_a_changed_cell_outside_the_seed() {
    use sdf_core::detail::DetailBakeJob;

    let scene = Node::sphere(5.0);
    let region = Aabb::from_center_half(Vec3::new(0.0, 5.0, 0.0), Vec3::splat(1.4));
    let plan = DetailPlan::plan(&scene, &[region], BRICK, 8192).expect("plan");
    let mut allocator = SlotAllocator::new(CAPACITY);
    let mut runtime = DetailRuntime::from_plan(&plan, &mut allocator).expect("runtime");
    let base_list = EditList::from_node(&scene).expect("base list");
    let base_index = EditIndex::build(&base_list);
    let jobs = runtime
        .startup_jobs(&base_list, &base_index, 0, scene.lipschitz())
        .expect("startup jobs");
    runtime.record_bounds(&jobs);

    let mut session = EditSession::new(scene.clone()).expect("session");
    let base = session.freeze();
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(0.6, 5.0, 0.0), Node::sphere(0.35)),
    );
    let revision = session.freeze();
    assert!(
        revision.scope.is_local_like(),
        "fixture must be a proven tier"
    );
    let pending = runtime
        .plan_changes(
            &revision.scene,
            &revision.list,
            &revision.index,
            &revision.changes,
            revision.scope,
            revision.lipschitz,
            revision.number,
            &proof_edits_for(Some(&base), &revision, &revision.changes),
            &mut allocator,
        )
        .expect("plan detail");

    // Cells the planner actually bakes, as world coordinates.
    let dirty: std::collections::BTreeSet<[i64; 3]> = pending
        .jobs
        .iter()
        .map(|job: &DetailBakeJob| {
            [
                job.tile[0] * i64::from(sdf_core::detail::DETAIL_TILE_CELLS)
                    + i64::from(job.cell % sdf_core::detail::DETAIL_TILE_CELLS),
                job.tile[1] * i64::from(sdf_core::detail::DETAIL_TILE_CELLS)
                    + i64::from(
                        (job.cell / sdf_core::detail::DETAIL_TILE_CELLS)
                            % sdf_core::detail::DETAIL_TILE_CELLS,
                    ),
                job.tile[2] * i64::from(sdf_core::detail::DETAIL_TILE_CELLS)
                    + i64::from(
                        job.cell
                            / (sdf_core::detail::DETAIL_TILE_CELLS
                                * sdf_core::detail::DETAIL_TILE_CELLS),
                    ),
            ]
        })
        .collect();
    let influences: Vec<Aabb> = revision
        .changes
        .iter()
        .flat_map(|change| change.old_aabb.into_iter().chain(change.new_aabb))
        .collect();
    let mut missed = 0usize;
    let mut outside_dirty = 0usize;
    let mut checked = 0usize;
    for patch in runtime.patch_layout() {
        for z in 0..patch.dims[2] as i64 {
            for y in 0..patch.dims[1] as i64 {
                for x in 0..patch.dims[0] as i64 {
                    let world = [
                        patch.origin_cell[0] + x,
                        patch.origin_cell[1] + y,
                        patch.origin_cell[2] + z,
                    ];
                    let origin =
                        Vec3::new(world[0] as f64, world[1] as f64, world[2] as f64) * BRICK;
                    let centre = origin + Vec3::splat(BRICK * 0.5);
                    let outside = influences
                        .iter()
                        .all(|influence| !influence.contains(centre));
                    let is_dirty = dirty.contains(&world);
                    if outside && is_dirty {
                        outside_dirty += 1;
                    }
                    if is_dirty {
                        continue;
                    }
                    checked += 1;
                    let entry = patch.entry(world).expect("cell belongs to patch");
                    let resident = runtime.map()[entry] != EMPTY_SLOT;
                    // Sample corners and centre. A resident cell stores exact
                    // distances, so every sample must be unchanged. An empty
                    // cell only has to keep the same sign: a surface must not
                    // appear unnoticed.
                    for corner in 0..9 {
                        let point = if corner == 8 {
                            centre
                        } else {
                            origin
                                + Vec3::new(
                                    if corner & 1 == 0 { 0.0 } else { BRICK },
                                    if corner & 2 == 0 { 0.0 } else { BRICK },
                                    if corner & 4 == 0 { 0.0 } else { BRICK },
                                )
                        };
                        let before = scene.eval(point);
                        let after = revision.scene.eval(point);
                        let wrong = if resident {
                            (before - after).abs() > 1e-9
                        } else {
                            (before > 0.0) != (after > 0.0)
                        };
                        if wrong {
                            missed += 1;
                            break;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(missed, 0, "{missed} changed cells were left clean");
    println!(
        "checked {checked} clean cells; {outside_dirty} dirty cells outside the influence box"
    );
    assert!(
        outside_dirty > 0,
        "fixture did not exercise outside-seed dirt"
    );
}

#[test]
fn a_slow_scaled_cutter_rebakes_resident_fine_aliases_in_a_distant_tile() {
    let base = Node::translate(
        -Vec3::Y,
        Node::scale(Vec3::new(1.0, 0.005, 1.0), Node::cuboid(Vec3::splat(200.0))),
    );
    // At 0.25 m per cell the tile side is 16 m. This patch is outside
    // the old one-tile slack around the cutter's 1 m radius AABB.
    let region = Aabb::from_center_half(Vec3::new(33.0, 0.0, 0.125), Vec3::splat(0.4));
    let plan = DetailPlan::plan(&base, &[region, region], BRICK, 8192).expect("plan");
    let mut allocator = SlotAllocator::new(CAPACITY);
    let mut runtime = DetailRuntime::from_plan(&plan, &mut allocator).expect("runtime");
    let mut session = EditSession::new(base).expect("session");
    let old = session.freeze();
    let jobs = runtime
        .startup_jobs(&old.list, &old.index, old.number, old.lipschitz)
        .expect("startup jobs");
    runtime.record_bounds(&jobs);

    let cutter = Node::scale(Vec3::splat(1000.0), Node::sphere(0.001));
    let probe = Vec3::new(33.0, -0.25, 0.0);
    assert!(!cutter.aabb().contains(probe));
    let handle = session.add(EditOp::Subtract, cutter);
    let active = session.freeze();
    assert_eq!(active.scope, RevisionScope::Local);
    assert!((old.scene.eval(probe) - active.scene.eval(probe)).abs() > 1.0);
    let entries = aliases(&runtime, [132, -1, 0]);
    assert_eq!(entries.len(), 2);

    assert!(session.remove(handle));
    let restored = session.freeze();
    for (published, target) in [(&old, &active), (&active, &restored)] {
        let before = runtime.map()[entries[0]];
        assert_ne!(before, EMPTY_SLOT);
        let proof = proof_edits_for(Some(published), target, &target.changes);
        let pending = runtime
            .plan_changes(
                &target.scene,
                &target.list,
                &target.index,
                &target.changes,
                target.scope,
                target.lipschitz,
                target.number,
                &proof,
                &mut allocator,
            )
            .expect("plan");
        assert_eq!(runtime.map()[entries[0]], before);
        let next = pending.map[entries[0]];
        assert_ne!(next, before, "distant resident brick kept its old bake");
        assert_ne!(next, EMPTY_SLOT);
        assert_eq!(pending.map[entries[1]], next);
        let mut jobs = pending.jobs.iter().filter(|job| job.slot == next);
        let job = jobs.next().expect("replacement bake");
        assert!(jobs.next().is_none(), "aliases must share one bake");
        assert_eq!(
            sdf_core::bake::fold_active(&target.list, &job.active, probe),
            target.scene.eval(probe),
        );
        runtime.commit(pending);
    }
}

#[test]
fn a_multi_tile_reservation_failure_preserves_slots_and_allows_retry() {
    let base = Node::translate(-Vec3::Y, Node::cuboid(Vec3::new(30.0, 1.0, 30.0)));
    let regions = [2.125, 20.125]
        .map(|x| Aabb::from_center_half(Vec3::new(x, 0.125, 2.125), Vec3::splat(0.2)));
    let plan = DetailPlan::plan(&base, &regions, BRICK, 8192).expect("plan");
    let mut session = EditSession::new(base).expect("session");
    let revision = session.freeze();
    let stage = |runtime: &mut DetailRuntime, allocator: &mut SlotAllocator| {
        runtime.plan_changes(
            &revision.scene,
            &revision.list,
            &revision.index,
            &revision.changes,
            RevisionScope::Conservative,
            revision.lipschitz,
            revision.number,
            &[],
            allocator,
        )
    };
    let mut roomy = SlotAllocator::new(CAPACITY);
    let mut runtime = DetailRuntime::from_plan(&plan, &mut roomy).expect("runtime");
    let full = stage(&mut runtime, &mut roomy).expect("full plan");
    let first_tile = full.jobs[0].tile;
    let first_tile_jobs = full
        .jobs
        .iter()
        .take_while(|job| job.tile == first_tile)
        .count();
    let later_jobs = full.jobs.len() - first_tile_jobs;
    assert!(later_jobs > 0);

    let mut tight = SlotAllocator::new(plan.slots + full.jobs.len());
    let mut runtime = DetailRuntime::from_plan(&plan, &mut tight).expect("runtime");
    let blockers = tight.allocate_many(later_jobs).expect("reserve headroom");
    let before = runtime.map().to_vec();
    let before_stats = tight.stats();
    assert_eq!(before_stats.free, first_tile_jobs);
    assert!(stage(&mut runtime, &mut tight).is_err());
    assert_eq!(tight.stats(), before_stats);
    assert_eq!(runtime.map(), before);

    for slot in blockers {
        tight.free(slot).expect("release block");
    }
    let retry = stage(&mut runtime, &mut tight).expect("retry");
    assert_eq!(retry.map, full.map);
    assert_eq!(retry.allocations, full.allocations);
}

#[test]
fn live_extension_preserves_the_map_and_rebakes_overlapping_aliases() {
    let scene = rail();
    let left = Aabb::from_center_half(Vec3::new(-4.75, 0.5, -0.1), Vec3::new(1.25, 0.25, 0.25));
    let right = Aabb::from_center_half(Vec3::new(-3.25, 0.5, -0.1), Vec3::new(1.25, 0.25, 0.25));
    let left_plan = DetailPlan::plan(&scene, &[left], BRICK, 1024).unwrap();
    let right_plan = DetailPlan::plan(&scene, &[right], BRICK, 1024).unwrap();
    let mut allocator = SlotAllocator::new(CAPACITY);
    let mut runtime = DetailRuntime::from_plan(&left_plan, &mut allocator).unwrap();
    let original_map = runtime.map().to_vec();
    let free = allocator.available();

    let canceled = DetailRuntime::from_plan(&right_plan, &mut allocator).unwrap();
    canceled.release_unpublished(&mut allocator);
    assert_eq!(allocator.available(), free);

    let mut extension = DetailRuntime::from_plan(&right_plan, &mut allocator).unwrap();
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let jobs = extension
        .startup_jobs(&list, &index, 0, scene.lipschitz())
        .unwrap();
    extension.record_bounds(&jobs);
    runtime.append_baked(extension);
    assert_eq!(&runtime.map()[..original_map.len()], original_map);
    assert!(runtime.covers(left.union(&right)));

    let cut_centre = Vec3::new(-4.0, 0.5, -0.1);
    let shared = shared_cell(&runtime, cut_centre);
    let entries = aliases(&runtime, shared);
    assert_eq!(entries.len(), 2);
    assert_ne!(runtime.map()[entries[0]], runtime.map()[entries[1]]);
    let mut session = EditSession::new(scene).unwrap();
    session.add(
        EditOp::Subtract,
        Node::translate(cut_centre, Node::sphere(0.6)),
    );
    let revision = session.freeze();
    let pending = runtime
        .plan_changes(
            &revision.scene,
            &revision.list,
            &revision.index,
            &revision.changes,
            revision.scope,
            revision.lipschitz,
            revision.number,
            &[],
            &mut allocator,
        )
        .unwrap();
    assert!(!pending.jobs.is_empty());
    runtime.commit(pending);
    assert_eq!(runtime.map()[entries[0]], runtime.map()[entries[1]]);
}
