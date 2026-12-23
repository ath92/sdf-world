//! Phase 7 streaming state: recenter diffs, reuse, retirement, and budgets.
//!
//! These run the real planner and the ring ownership rule, so a recenter that
//! would leave a hole shows up as an occupancy mismatch against a fresh stack.

use sdf_core::brickmap::{BRICK_GRID, EMPTY_SLOT};
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::clipmap_stream::{ClipmapStream, PlanBudget, StreamView};
use sdf_core::platform::Clock;
use sdf_core::revision::EditSession;
use sdf_core::{EditIndex, EditList, EditOp, Node, StreamJob, UNRESOLVED_SLOT, Vec3};
use std::time::Duration;

fn config(levels: u32) -> ClipmapConfig {
    ClipmapConfig {
        base_extent: 16.0,
        levels,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    }
}

fn scene() -> Node {
    // A bounded ground disk: its surface crosses every level's edge band, so a
    // recenter really does have bricks to plan and bake.
    Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ])
}

#[test]
fn regional_recenter_aims_both_fine_levels_and_retains_their_fallback() {
    let regional = ClipmapConfig {
        coverage: Coverage::RingRegions(2),
        ..config(3)
    };
    let initial = Clipmap::around(regional, Vec3::ZERO).unwrap();
    let plan = ClipmapPlan::plan(&scene(), initial.clone(), atlas_capacity(512)).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512)).unwrap();
    let focus = Vec3::X * 2.5;
    let expected = Clipmap::around(regional, focus).unwrap();

    stream.maybe_recenter(focus).expect("regional recenter");
    let pending = stream.pending_clipmap().expect("staged origins");
    assert_eq!(pending.levels()[..2], expected.levels()[..2]);
    assert_ne!(initial.levels()[1], expected.levels()[1]);
    assert_eq!(pending.levels()[2], initial.levels()[2]);
    assert_ne!(initial.levels()[2], expected.levels()[2]);
}

#[test]
fn regional_recenter_can_keep_the_l1_fallback_until_l0_leaves_it() {
    let regional = ClipmapConfig {
        coverage: Coverage::RingRegions(2),
        ..config(3)
    };
    let initial = Clipmap::around(regional, Vec3::ZERO).unwrap();
    let plan = ClipmapPlan::plan(&scene(), initial.clone(), atlas_capacity(512)).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512)).unwrap();
    stream.set_prefer_small_regional_recenters(true);

    let near = Vec3::X * 2.5;
    stream.maybe_recenter(near).unwrap();
    assert!(stream.ready_to_publish());
    assert_eq!(stream.publish().unwrap().dirty_levels, vec![0]);
    assert_eq!(stream.clipmap().levels()[1..], initial.levels()[1..]);

    let far = Vec3::X * 11.0;
    let expected = Clipmap::around(regional, far).unwrap();
    stream.maybe_recenter(far).unwrap();
    assert!(stream.ready_to_publish());
    assert_eq!(stream.publish().unwrap().dirty_levels, vec![0, 1]);
    assert_eq!(stream.clipmap().levels()[..2], expected.levels()[..2]);
    assert_eq!(stream.clipmap().level(2), initial.level(2));
    stream.validate_published().unwrap();
}

#[test]
fn world_pages_restore_slots_after_a_round_trip() {
    let scene = Node::sphere(3.0);
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(3),
        ..config(3)
    };
    let initial = Clipmap::around(config, Vec3::X * -1.0).unwrap();
    let plan = ClipmapPlan::plan(&scene, initial.clone(), atlas_capacity(512)).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512)).unwrap();
    assert!(stream.enable_world_pages());
    let original = stream.published_cells(0).unwrap().to_vec();
    let remote = Vec3::X * 100.0;
    stream.maybe_recenter(remote).unwrap();
    assert!(stream.ready_to_publish());
    stream.publish().unwrap();
    assert!(stream.cached_world_slots() > 0);

    let returning = stream.maybe_recenter(initial.focus()).unwrap();
    assert!(returning.world_page_reuses > 0);
    assert!(stream.ready_to_publish());
    let publication = stream.publish().unwrap();
    assert!(publication.baked_slots.is_empty());
    for (&old, &new) in original.iter().zip(stream.published_cells(0).unwrap()) {
        if old < sdf_core::UNRESOLVED_SLOT {
            assert_eq!(old, new);
        }
    }
    stream.validate_published().unwrap();
}

#[test]
fn static_camera_plans_restore_regional_occupancy_on_a_revisit() {
    let scene = Node::sphere(11.0);
    let mut session = EditSession::new(scene).unwrap();
    let revision = session.freeze();
    let cfg = ClipmapConfig {
        coverage: Coverage::RingRegions(2),
        ..config(3)
    };
    let plan = ClipmapPlan::plan(
        &revision.scene,
        Clipmap::around(cfg, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512)).unwrap();
    stream.set_revision(revision.clone());
    stream.enable_static_camera_plans();
    stream.set_camera_work_budget(true);

    let mut visit = |focus| {
        for _ in 0..200 {
            if !stream.has_pending_update() && stream.maybe_recenter(focus).is_none() {
                return;
            }
            let jobs = stream
                .plan_pending_with_budget(
                    &revision.scene,
                    &revision.list,
                    &revision.index,
                    view(),
                    PlanBudget::CameraWork {
                        checks: 8192,
                        deadline: None,
                    },
                    None,
                )
                .unwrap();
            stream.acknowledge(&jobs).unwrap();
            if stream.ready_to_publish() || stream.regional_publication_ready() {
                stream.publish().unwrap();
            }
        }
        panic!("not settled at {focus:?}");
    };
    let far = Vec3::X * 10.0;
    visit(far);
    visit(Vec3::ZERO);
    visit(far);
    assert!(stream.stats().static_plan_hits > 0);
    assert!(stream.stats().static_plan_cells > 0);
    let reference = ClipmapPlan::plan(
        &revision.scene,
        stream.clipmap().clone(),
        atlas_capacity(512),
    )
    .unwrap();
    for (level, reference_level) in reference.levels.iter().take(2).enumerate() {
        for (&actual, &expected) in stream
            .published_cells(level)
            .unwrap()
            .iter()
            .zip(&reference_level.cells)
        {
            assert_ne!(actual, UNRESOLVED_SLOT);
            assert_eq!(actual == EMPTY_SLOT, expected == EMPTY_SLOT);
        }
    }
    stream.validate_published().unwrap();
}

#[test]
fn static_camera_bakes_reuse_coarse_slots_on_the_regular_grid() {
    let mut session = EditSession::new(Node::sphere(28.0)).unwrap();
    let revision = session.freeze();
    let shape = ClipmapConfig {
        coverage: Coverage::RingRegions(3),
        ..config(3)
    };
    let plan = ClipmapPlan::plan(
        &revision.scene,
        Clipmap::around(shape, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512)).unwrap();
    stream.set_revision(revision);
    stream.seed_bounds().unwrap();
    stream.enable_static_camera_bakes();
    let original = stream.published_cells(2).unwrap().to_vec();
    stream.maybe_recenter(Vec3::X * 100.0).unwrap();
    assert!(stream.ready_to_publish());
    stream.publish().unwrap();
    stream.maybe_recenter(Vec3::ZERO).unwrap();
    assert!(stream.ready_to_publish());
    assert!(stream.publish().unwrap().baked_slots.is_empty());
    let restored = original
        .iter()
        .zip(stream.published_cells(2).unwrap())
        .filter(|&(&old, &new)| old < UNRESOLVED_SLOT && old == new)
        .count();
    assert!(restored > 0);
    assert_eq!(restored as u64, stream.stats().static_bake_slots);
    assert!(
        !stream
            .published_cells(0)
            .unwrap()
            .iter()
            .any(|&slot| slot < UNRESOLVED_SLOT)
    );
    stream.validate_published().unwrap();

    let coarse = stream.clipmap().level(2).unwrap();
    let probe = original
        .iter()
        .zip(stream.published_cells(2).unwrap())
        .position(|(&old, &new)| old < UNRESOLVED_SLOT && old == new)
        .unwrap();
    let grid = coarse.grid() as usize;
    let coord = [probe % grid, probe / grid % grid, probe / (grid * grid)];
    let size = coarse.brick_size();
    let centre = coarse.origin() + Vec3::from_array(coord.map(|c| c as f64 + 0.5)) * size;
    stream.maybe_recenter(Vec3::X * 100.0).unwrap();
    stream.publish().unwrap();
    session.add(
        EditOp::Subtract,
        Node::translate(centre, Node::sphere(size)),
    );
    let edited = session.freeze();
    assert!(stream.queue_revision(edited.clone()));
    stream.maybe_recenter(Vec3::X * 100.0).unwrap();
    drain(
        &mut stream,
        &edited.scene,
        &edited.list,
        &edited.index,
        4096,
    );
    assert!(stream.publish().unwrap().edited);
    let before = stream.stats().static_bake_slots;
    stream.maybe_recenter(Vec3::ZERO).unwrap();
    stream.publish().unwrap();
    assert_eq!(stream.published_cells(2).unwrap()[probe], UNRESOLVED_SLOT);
    assert!(stream.stats().static_bake_slots > before);
    stream.validate_published().unwrap();
}

#[test]
fn world_pages_discard_cached_slots_when_an_edit_publishes() {
    let scene = Node::sphere(3.0);
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(3),
        ..config(3)
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512)).unwrap();
    assert!(stream.enable_world_pages());
    let remote = Vec3::X * 100.0;
    stream.maybe_recenter(remote).unwrap();
    stream.publish().unwrap();
    assert!(stream.cached_world_slots() > 0);

    let mut session = EditSession::new(scene).unwrap();
    session.add(
        sdf_core::EditOp::Union,
        Node::translate(Vec3::Y * 4.0, Node::sphere(0.5)),
    );
    let revision = session.freeze();
    assert!(stream.queue_revision(revision.clone()));
    stream.maybe_recenter(remote).unwrap();
    drain(
        &mut stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        4096,
    );
    assert!(stream.publish().unwrap().edited);
    assert_eq!(stream.cached_world_slots(), 0);
    assert_eq!(
        stream.maybe_recenter(Vec3::ZERO).unwrap().world_page_reuses,
        0
    );
    stream.validate_published().unwrap();
}

fn stack(focus: Vec3, levels: u32) -> ClipmapPlan {
    ClipmapPlan::plan(
        &scene(),
        Clipmap::around(config(levels), focus).expect("clipmap"),
        atlas_capacity(512),
    )
    .expect("plan")
}

fn fresh_at(focus: Vec3, levels: u32) -> Vec<Vec<bool>> {
    let plan = stack(focus, levels);
    plan.levels
        .iter()
        .map(|level| level.cells.iter().map(|slot| *slot != EMPTY_SLOT).collect())
        .collect()
}

fn view() -> StreamView {
    StreamView::new(
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, -1.0),
        45.0_f64.to_radians(),
        1.0,
    )
}

fn drain(
    stream: &mut ClipmapStream,
    scene: &Node,
    list: &EditList,
    index: &EditIndex,
    budget: usize,
) -> Vec<sdf_core::clipmap_stream::StreamJob> {
    let mut jobs = Vec::new();
    for _ in 0..10_000 {
        let before = stream.pending_bricks();
        if before == 0 {
            return jobs;
        }
        let batch = stream
            .plan_pending(scene, list, index, view(), budget)
            .expect("plan pending");
        // Submission on the queue is what makes a bake publishable.
        stream.acknowledge(&batch).expect("acknowledge");
        jobs.extend(batch);
        assert!(
            stream.pending_bricks() < before,
            "plan_pending made no progress with {before} edge bricks queued"
        );
    }
    panic!("stream never drained");
}

#[test]
fn adopting_a_plan_keeps_the_same_windows_and_slots() {
    let plan = stack(Vec3::ZERO, 2);
    let stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(64.0);
    assert_eq!(stream.level_count(), 2);
    assert_eq!(stream.resident_total(), plan.total_slots);
    assert_eq!(stream.atlas_in_use(), plan.total_slots);
    for (level, level_plan) in plan.levels.iter().enumerate().take(2) {
        let expected = level_plan
            .cells
            .iter()
            .filter(|slot| **slot != EMPTY_SLOT)
            .count();
        assert_eq!(stream.resident_count(level), expected);
        assert_eq!(stream.published_cells(level).unwrap().len(), 262_144);
    }
}

#[test]
fn regional_level_count_leaves_a_complete_fallback() {
    let cfg = |count| ClipmapConfig {
        coverage: Coverage::RingRegions(count),
        ..config(4)
    };
    assert_eq!(Clipmap::new(cfg(0)).unwrap().region_levels(), 0);
    assert_eq!(Clipmap::new(cfg(2)).unwrap().region_levels(), 2);
    assert_eq!(Clipmap::new(cfg(u32::MAX)).unwrap().region_levels(), 3);
    assert_eq!(
        Clipmap::new(ClipmapConfig {
            levels: 1,
            ..cfg(3)
        })
        .unwrap()
        .region_levels(),
        0
    );
}

#[test]
fn geometric_refinement_rechecks_zoom_and_retains_published_bricks() {
    let scene = Node::sphere(1.0);
    let config = ClipmapConfig {
        base_extent: 4.0,
        coverage: Coverage::RingRegions(1),
        ..config(3)
    };
    let clipmap = Clipmap::new(config).unwrap();
    let capacity = atlas_capacity(320);
    let plan = ClipmapPlan::plan_with_deferred_levels(&scene, clipmap, capacity, 1).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, capacity).unwrap();
    let mut session = EditSession::new(scene).unwrap();
    let revision = session.freeze();
    stream.set_revision(revision.clone());
    stream.seed_bounds().unwrap();
    assert!(!stream.enable_geometric_refinement(800, f64::NAN));
    assert!(!stream.enable_geometric_refinement(800, 0.0));
    assert!(stream.enable_geometric_refinement(800, 0.1));
    for slot in plan.level_range(1) {
        let generation = stream.slot_generation(slot).unwrap();
        stream.apply_geometric_error(slot, generation, 0.001);
        stream.apply_geometric_error(slot, generation + 1, 100.0);
    }
    let camera = |z| StreamView::new(Vec3::Z * z, -Vec3::Z, std::f64::consts::FRAC_PI_2, 1.0);
    // At 12 m even the closest region projects well below 0.1 pixels.
    assert!(stream.update_camera(camera(12.0), Vec3::ZERO).is_none());
    assert!(!stream.has_deferred_camera_work(Vec3::ZERO));
    assert!(stream.deferred_geometric_regions().unwrap() > 0);
    assert!(
        stream
            .published_cells(0)
            .unwrap()
            .iter()
            .all(|&s| s == UNRESOLVED_SLOT)
    );
    assert!(stream.resident_count(1) > 0);

    // Keep the focus exactly fixed while crossing the pixel threshold.
    stream.update_camera(camera(4.0), Vec3::ZERO).unwrap();
    let jobs = drain(
        &mut stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        8192,
    );
    assert!(!jobs.is_empty());
    assert!(jobs.iter().all(|job| job.level == 0));
    stream.publish().unwrap();
    let fine = stream.resident_count(0);
    assert!(fine > 0);
    assert!(stream.update_camera(camera(12.0), Vec3::ZERO).is_none());
    assert_eq!(stream.resident_count(0), fine);
    assert!(!stream.has_deferred_camera_work(Vec3::ZERO));
    stream.validate_published().unwrap();

    // A brush on a previously coarse patch must see the unresolved cells.
    stream.set_prioritize_edit_regions(true);
    session.add(EditOp::Union, Node::translate(-Vec3::Z, Node::sphere(0.25)));
    let edited = session.freeze();
    assert!(stream.queue_revision(edited.clone()));
    assert_eq!(stream.deferred_geometric_regions(), Some(0));
    stream.update_camera(camera(12.0), Vec3::ZERO).unwrap();
    drain(
        &mut stream,
        &edited.scene,
        &edited.list,
        &edited.index,
        8192,
    );
    stream.publish().unwrap();
    stream.update_camera(camera(12.0), Vec3::ZERO).unwrap();
    let jobs = drain(
        &mut stream,
        &edited.scene,
        &edited.list,
        &edited.index,
        8192,
    );
    assert!(jobs.iter().any(|job| job.level == 0));
    stream.publish().unwrap();
    stream.validate_published().unwrap();
}

#[test]
fn brush_hover_refines_local_mirrors_once_and_yields_to_edits() {
    let scene = Node::sphere(1.0);
    let clipmap = Clipmap::new(ClipmapConfig {
        base_extent: 4.0,
        coverage: Coverage::RingRegions(1),
        ..config(3)
    })
    .unwrap();
    let capacity = atlas_capacity(320);
    let plan = ClipmapPlan::plan_with_deferred_levels(&scene, clipmap, capacity, 1).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, capacity).unwrap();
    let mut session = EditSession::new(scene).unwrap();
    let revision = session.freeze();
    stream.set_revision(revision.clone());
    stream.seed_bounds().unwrap();
    let points = [Vec3::X, -Vec3::X];
    assert_eq!(stream.pre_refine_brush(&points, 0.1), 0);
    assert!(stream.enable_geometric_refinement(720, 0.15));
    for slot in plan.level_range(1) {
        stream.apply_geometric_error(slot, stream.slot_generation(slot).unwrap(), 0.0);
    }
    assert!(stream.update_camera(view(), Vec3::ZERO).is_none());
    let deferred = stream.deferred_geometric_regions().unwrap();
    stream.set_hold_fine_regions(true);
    assert_eq!(stream.pre_refine_brush(&points, 0.1), 0);
    stream.set_hold_fine_regions(false);
    assert_eq!(stream.pre_refine_brush(&[Vec3::Z * 50.0], 0.1), 0);
    stream.set_edit_headroom(capacity);
    assert_eq!(stream.pre_refine_brush(&points, 0.1), 0);
    stream.set_edit_headroom(2048);
    let count = stream.pre_refine_brush(&points, 0.1);
    assert!(count > 0 && count < deferred);
    assert_eq!(stream.pre_refine_brush(&points, 0.1), 0);
    assert_eq!(stream.resident_count(0), 0);
    let jobs = drain(
        &mut stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        8192,
    );
    assert!(jobs.iter().all(|job| job.level == 0));
    stream.publish().unwrap();
    assert_eq!(stream.revision_number(), revision.number);
    let level = stream.clipmap().level(0).unwrap();
    let slot = |p| {
        stream.published_cells(0).unwrap()
            [level.brick_index(level.brick_coords(p).unwrap()) as usize]
    };
    for point in points {
        assert!(slot(point) < UNRESOLVED_SLOT);
    }
    assert_eq!(slot(Vec3::ZERO), UNRESOLVED_SLOT);
    assert_eq!(slot(Vec3::Z), UNRESOLVED_SLOT);
    assert!(!stream.has_deferred_camera_work(Vec3::ZERO));
    assert_eq!(stream.pre_refine_brush(&points, 0.1), 0);
    stream.validate_published().unwrap();

    // A broad speculative request must stay bounded and cannot delay a dab.
    let batch = stream.pre_refine_brush(&[Vec3::Z], 100.0);
    assert!(batch > 0 && batch < 100);
    session.add(EditOp::Union, Node::translate(Vec3::Z, Node::sphere(0.25)));
    let edited = session.freeze();
    assert!(stream.queue_revision(edited.clone()));
    assert_eq!(stream.pre_refine_brush(&points, 0.1), 0);
    stream.update_camera(view(), Vec3::ZERO).unwrap();
    assert_eq!(stream.pending_revision().unwrap().number, edited.number);
    drain(
        &mut stream,
        &edited.scene,
        &edited.list,
        &edited.index,
        8192,
    );
    assert!(stream.publish().unwrap().edited);
    stream.validate_published().unwrap();
}

#[test]
fn unknown_parent_errors_refine_and_multistage_stacks_bypass_the_policy() {
    for count in [1, 2] {
        let config = ClipmapConfig {
            base_extent: 4.0,
            coverage: Coverage::RingRegions(count),
            ..config(3)
        };
        let capacity = atlas_capacity(320);
        let plan = ClipmapPlan::plan_with_deferred_levels(
            &Node::sphere(1.0),
            Clipmap::new(config).unwrap(),
            capacity,
            count as usize,
        )
        .unwrap();
        let mut stream = ClipmapStream::from_plan(&plan, capacity).unwrap();
        assert_eq!(stream.enable_geometric_refinement(720, 1.0), count == 1);
        for slot in plan.level_range(1) {
            let generation = stream.slot_generation(slot).unwrap();
            stream.apply_geometric_error(slot, generation, f32::NAN);
            stream.apply_geometric_error(slot, generation + 1, 0.0);
        }
        let far = StreamView::new(Vec3::Z * 100.0, -Vec3::Z, 1.0, 1.0);
        assert!(stream.update_camera(far, Vec3::ZERO).is_some());
    }
}

#[test]
fn distance_gated_levels_load_lazily_and_recover_edits_after_unloading() {
    let scene = Node::sphere(1.0);
    let config = ClipmapConfig {
        base_extent: 4.0,
        coverage: Coverage::RingRegions(2),
        ..config(3)
    };
    let clipmap = Clipmap::new(config).unwrap();
    let capacity = atlas_capacity(320);
    let plan = ClipmapPlan::plan_with_deferred_levels(&scene, clipmap, capacity, 2).unwrap();
    assert_eq!(plan.level_slots()[..2], [0, 0]);
    let mut session = EditSession::new(scene).unwrap();
    let initial = std::sync::Arc::new(sdf_core::SceneRevision::from_list(
        0,
        session.composed_list(),
    ));
    let mut stream = ClipmapStream::from_plan(&plan, capacity).unwrap();
    stream.set_revision(initial.clone());
    stream.seed_bounds().unwrap();
    stream.set_distance_held_levels(2);
    assert!(!stream.has_deferred_camera_work(Vec3::ZERO));
    assert!(stream.maybe_recenter(Vec3::ZERO).is_none());
    assert!(
        stream
            .published_cells(0)
            .unwrap()
            .iter()
            .all(|&slot| slot == UNRESOLVED_SLOT)
    );

    // A stroke at a distance bakes only the original level.
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(0.7, 0.0, 0.0), Node::sphere(0.5)),
    );
    let revision = session.freeze();
    assert!(stream.queue_revision(revision.clone()));
    stream.maybe_recenter(Vec3::ZERO).unwrap();
    let jobs = drain(
        &mut stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        8192,
    );
    assert!(!jobs.is_empty());
    assert!(jobs.iter().all(|job| job.level == 2));
    stream.publish().unwrap();
    assert_eq!(stream.resident_count(0), 0);
    assert_eq!(stream.resident_count(1), 0);

    let settle = |stream: &mut ClipmapStream| {
        for _ in 0..2000 {
            if !stream.has_pending_update() && !stream.has_deferred_camera_work(Vec3::ZERO) {
                return;
            }
            stream.update_camera(view(), Vec3::ZERO);
            let jobs = stream
                .plan_pending(
                    &revision.scene,
                    &revision.list,
                    &revision.index,
                    view(),
                    8192,
                )
                .unwrap();
            stream.acknowledge(&jobs).unwrap();
            if stream.ready_to_publish() {
                stream.publish().unwrap();
            }
            stream.tick();
        }
        panic!("distance gate did not settle");
    };
    stream.set_distance_held_levels(1);
    settle(&mut stream);
    assert_eq!(stream.resident_count(0), 0);
    assert!(stream.resident_count(1) > 0);
    stream.set_distance_held_levels(0);
    settle(&mut stream);
    let fresh = ClipmapPlan::plan(&revision.scene, stream.clipmap().clone(), capacity).unwrap();
    for (level, expected) in fresh.levels.iter().enumerate() {
        for (&actual, &expected) in stream
            .published_cells(level)
            .unwrap()
            .iter()
            .zip(&expected.cells)
        {
            assert_ne!(actual, UNRESOLVED_SLOT);
            assert_eq!(actual == EMPTY_SLOT, expected == EMPTY_SLOT);
        }
    }
    let resident = stream.atlas_in_use();
    stream.set_distance_held_levels(2);
    settle(&mut stream);
    assert_eq!(stream.resident_count(0), 0);
    assert_eq!(stream.resident_count(1), 0);
    stream.tick();
    stream.tick();
    assert!(stream.atlas_in_use() < resident);
    stream.validate_published().unwrap();

    // Zooming out mid-refill cancels that fine-region batch without publishing
    // its stale allocations or resuming held work.
    stream.set_distance_held_levels(0);
    stream.update_camera(view(), Vec3::ZERO).unwrap();
    let jobs = stream
        .plan_pending(&revision.scene, &revision.list, &revision.index, view(), 64)
        .unwrap();
    stream.acknowledge(&jobs).unwrap();
    stream.set_distance_held_levels(2);
    settle(&mut stream);
    assert_eq!(stream.resident_count(0), 0);
    assert_eq!(stream.resident_count(1), 0);
    assert!(!stream.has_pending_update());
    stream.validate_published().unwrap();
}

#[test]
fn fixed_fallback_keeps_bricks_initially_hidden_by_a_moving_ring() {
    let scene = Node::sphere(3.0);
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        ..config(2)
    };
    let lattice = Clipmap::new(config)
        .unwrap()
        .with_world_fallback(scene.aabb())
        .unwrap();
    let capacity = atlas_capacity(512);
    let plan = ClipmapPlan::plan(&scene, lattice, capacity).unwrap();
    assert!(plan.levels[2].slots() > 0);
    let fallback = *plan.clipmap.world_fallback().unwrap();
    let mut stream = latest_camera_stream(&plan);
    let original_grid = stream.published_cells(2).unwrap().to_vec();
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    stream.maybe_recenter(Vec3::X * 80.0).unwrap();
    drain(&mut stream, &scene, &list, &index, 8192);
    let publication = stream.publish().unwrap();
    assert_eq!(publication.dirty_levels, vec![0, 1]);
    assert_eq!(stream.clipmap().world_fallback(), Some(&fallback));
    assert_eq!(stream.published_cells(2), Some(original_grid.as_slice()));
    stream.validate_published().unwrap();
}

#[test]
fn nine_moving_levels_leave_the_world_fallback_fixed() {
    let scene = Node::sphere(3.0);
    let capacity = atlas_capacity(512);
    let cfg = ClipmapConfig {
        coverage: Coverage::RingRegions(9),
        ..config(9)
    };
    let lattice = Clipmap::around(cfg, Vec3::X * -5000.0).unwrap();
    let plan = ClipmapPlan::plan(&scene, lattice, capacity).unwrap();
    let backing = *plan.clipmap.world_fallback().unwrap();
    assert_eq!(plan.clipmap.region_levels(), 9);
    assert!(backing.aabb().contains(scene.aabb().min));
    assert!(backing.aabb().contains(scene.aabb().max));
    assert!(plan.levels[9].slots() > 0);
    assert!(plan.levels[9].slots() < BRICK_GRID.pow(3) as usize);
    let mut stream = latest_camera_stream(&plan);
    let fallback_grid = stream.published_cells(9).unwrap().to_vec();
    let mut session = EditSession::new(scene).unwrap();
    stream.set_revision(session.freeze());

    let focus = Vec3::X * 5000.0;
    let started = stream.maybe_recenter(focus).unwrap();
    assert_eq!(started.level_moves, 9);
    assert_eq!(started.edge, 0);
    let publication = stream.publish().unwrap();
    assert_eq!(publication.dirty_levels, (0..9).collect::<Vec<_>>());
    assert_eq!(stream.clipmap().world_fallback(), Some(&backing));
    assert_eq!(stream.published_cells(9), Some(fallback_grid.as_slice()));
    assert!(
        stream
            .published_cells(8)
            .unwrap()
            .contains(&UNRESOLVED_SLOT)
    );

    session.add(EditOp::Union, Node::translate(focus, Node::sphere(3.0)));
    let revision = session.freeze();
    stream.queue_revision(revision.clone());
    assert!(stream.maybe_recenter(focus).is_none());
    assert!(
        stream
            .failed_reason()
            .unwrap()
            .contains("scene bounds grew")
    );
    assert_eq!(stream.published_cells(9), Some(fallback_grid.as_slice()));
    let rebuilt = ClipmapPlan::plan(&revision.scene, stream.clipmap().clone(), capacity).unwrap();
    assert!(
        rebuilt
            .clipmap
            .world_fallback()
            .unwrap()
            .aabb()
            .contains(focus)
    );
}

#[test]
fn l0_regions_publish_before_the_rest_and_keep_world_overlap() {
    let scene = Node::intersection([Node::sphere(24.0), Node::plane(Vec3::Y, 0.0)]);
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        ..config(3)
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut stream = latest_camera_stream(&plan);
    let grid = BRICK_GRID as usize;
    let cell = |x, y, z| x + grid * (y + grid * z);
    let before = stream.published_cells(0).unwrap()[cell(24, 31, 32)];
    assert!(before < UNRESOLVED_SLOT);

    let focus = Vec3::X * 2.0;
    let origins = stream.maybe_recenter(focus).unwrap();
    assert_eq!(origins.level_moves, 1);
    assert_eq!(origins.edge, 0);
    let move_publication = stream.publish().unwrap();
    assert!(move_publication.regions.is_none());
    let fine = stream.published_cells(0).unwrap();
    assert_eq!(fine[cell(16, 31, 32)], before);
    assert_eq!(fine[cell(16, 45, 32)], EMPTY_SLOT);
    assert_eq!(fine[cell(63, 31, 32)], UNRESOLVED_SLOT);

    let look = StreamView::new(Vec3::new(8.0, 0.2, 0.0), Vec3::X, 1.0, 1.0);
    stream.update_camera(look, focus).unwrap();
    let first = stream
        .plan_pending(&scene, &list, &index, look, 512)
        .unwrap();
    assert!(!first.is_empty());
    assert!(!stream.ready_to_publish());
    stream.acknowledge(&first).unwrap();
    let partial = stream.publish().unwrap();
    assert_eq!(partial.regions.as_ref().unwrap().bounds.len(), 1);
    assert_eq!(stream.stats().region_publications, 1);
    assert_eq!(partial.upload_bytes, 2048);
    assert_eq!(partial.baked_slots.len(), first.len());
    assert!(stream.pending_bricks() > 0);

    let missing = stream
        .published_cells(0)
        .unwrap()
        .iter()
        .filter(|&&slot| slot == UNRESOLVED_SLOT)
        .count();
    assert_eq!(missing, 8 * grid * grid - 512);
    // Reversing back to the original focus abandons the unfinished batch,
    // remapping the retained L0 cells without rebaking the whole window.
    let reverse = StreamView::new(Vec3::ZERO, -Vec3::X, 1.0, 1.0);
    stream.update_camera(reverse, Vec3::ZERO).unwrap();
    stream.publish().unwrap();
    assert_eq!(stream.published_cells(0).unwrap()[cell(24, 31, 32)], before);
    stream.validate_published().unwrap();
}

#[test]
fn an_edit_updates_coarse_coverage_and_prioritizes_its_missing_fine_region() {
    let base = scene();
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        ..config(2)
    };
    let capacity = atlas_capacity(512);
    let plan = ClipmapPlan::plan(
        &base,
        Clipmap::around(config, Vec3::ZERO).unwrap(),
        capacity,
    )
    .unwrap();
    let mut session = EditSession::new(base).unwrap();
    let mut stream = latest_camera_stream(&plan);
    stream.set_revision(session.freeze());
    stream.seed_bounds().unwrap();
    stream.set_prefer_edits_on_published_stack(true);
    stream.set_prioritize_edit_regions(true);

    let focus = Vec3::X * 2.0;
    stream.maybe_recenter(focus).unwrap();
    stream.publish().unwrap();
    let look = StreamView::new(Vec3::new(8.0, 2.0, 0.0), Vec3::X, 1.0, 1.0);
    stream.update_camera(look, focus).unwrap();

    let centre = Vec3::new(9.0, 2.0, 0.0);
    session.add(EditOp::Union, Node::translate(centre, Node::sphere(0.5)));
    let revision = session.freeze();
    assert!(stream.queue_revision(revision.clone()));
    stream.update_camera(look, focus).unwrap();
    let jobs = drain(
        &mut stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        4096,
    );
    assert!(jobs.iter().any(|job| job.level == 1));
    let published = stream.publish().unwrap();
    assert!(published.edited);
    assert!(published.regions.is_none());
    let fine = stream.clipmap().level(0).unwrap();
    let target_cell = fine.brick_index(fine.brick_coords(centre).unwrap()) as usize;
    assert_eq!(
        stream.published_cells(0).unwrap()[target_cell],
        UNRESOLVED_SLOT
    );
    assert_eq!(stream.revision_number(), revision.number);

    // A held stroke can have its next stamp waiting already. Give the
    // committed stamp one fine batch before admitting that next revision.
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(9.0, 3.0, 0.0), Node::sphere(0.25)),
    );
    let next = session.freeze();
    assert!(stream.queue_revision(next.clone()));
    let away = StreamView::new(Vec3::new(8.0, 2.0, 4.0), Vec3::Z, 1.0, 1.0);
    stream.update_camera(away, focus).unwrap();
    assert!(stream.update_camera(away, focus).is_none());
    assert_eq!(stream.queued_revisions(), 1);
    let jobs = drain(
        &mut stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        4096,
    );
    assert!(!jobs.is_empty());
    assert!(
        jobs.iter()
            .all(|job| job.level == 0 && job.revision == revision.number)
    );
    let regions = stream.publish().unwrap().regions.unwrap();
    assert!(
        regions.bounds.len() > 1,
        "the stamp crosses region boundaries"
    );
    let bricks = regions
        .bounds
        .iter()
        .map(|(min, max)| {
            (0..3)
                .map(|axis| max[axis] - min[axis] + 1)
                .product::<u32>()
        })
        .sum::<u32>();
    assert!(bricks <= 512);
    assert_ne!(
        stream.published_cells(0).unwrap()[target_cell],
        UNRESOLVED_SLOT
    );
    assert_eq!(stream.stats().edit_region_publications, 1);
    stream.update_camera(away, focus).unwrap();
    assert_eq!(stream.pending_revision().unwrap().number, next.number);
    stream.validate_published().unwrap();
}

#[test]
fn a_large_local_edit_publishes_coarse_first_then_refills_fine_regions() {
    let base = Node::sphere(2.0);
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        base_extent: 4.0,
        levels: 3,
        ..config(3)
    };
    let capacity = atlas_capacity(512);
    let plan = ClipmapPlan::plan(
        &base,
        Clipmap::around(config, Vec3::ZERO).unwrap(),
        capacity,
    )
    .unwrap();
    let mut session = EditSession::new(base).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, capacity).unwrap();
    stream.set_revision(session.freeze());
    stream.seed_bounds().unwrap();
    stream.set_progressive_edit_min_cells(Some(1));
    stream.set_prioritize_edit_regions(true);

    let centre = Vec3::new(0.0, 1.2, 1.6);
    let fine = stream.clipmap().level(0).unwrap();
    let target_cell = fine.brick_index(fine.brick_coords(centre).unwrap()) as usize;
    assert_ne!(
        stream.published_cells(0).unwrap()[target_cell],
        UNRESOLVED_SLOT,
        "fixture needs a resolved fine cell under the edit"
    );
    session.add(EditOp::Union, Node::translate(centre, Node::sphere(0.5)));
    let revision = session.freeze();
    assert!(stream.queue_revision(revision.clone()));
    stream.maybe_recenter(Vec3::ZERO).expect("edit transaction");
    let jobs = drain(
        &mut stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        4096,
    );
    assert!(!jobs.is_empty());
    assert!(
        jobs.iter().all(|job| job.level > 0),
        "level 0 should be deferred, scheduled {:?}",
        jobs.iter()
            .map(|job| (job.level, job.cell))
            .collect::<Vec<_>>()
    );
    assert!(stream.ready_to_publish());
    let published = stream.publish().unwrap();
    assert!(published.edited);
    assert_eq!(
        stream.published_cells(0).unwrap()[target_cell],
        UNRESOLVED_SLOT
    );
    assert_eq!(stream.revision_number(), revision.number);
    assert!(stream.stats().progressive_edits >= 1);
    assert!(stream.stats().deferred_edit_cells > 0);
    assert!(stream.has_deferred_camera_work(Vec3::ZERO));
    stream.validate_published().unwrap();

    // The complete fallback already carries the edit at the new revision.
    let fallback = stream.clipmap().level(1).unwrap();
    let fallback_cell = fallback.brick_index(fallback.brick_coords(centre).unwrap()) as usize;
    assert_ne!(
        stream.published_cells(1).unwrap()[fallback_cell],
        UNRESOLVED_SLOT
    );

    for _ in 0..256 {
        if !stream
            .published_cells(0)
            .unwrap()
            .contains(&UNRESOLVED_SLOT)
        {
            break;
        }
        let _ = stream.update_camera(view(), Vec3::ZERO);
        let _ = drain(
            &mut stream,
            &revision.scene,
            &revision.list,
            &revision.index,
            4096,
        );
        if stream.ready_to_publish() {
            let publication = stream.publish().unwrap();
            assert!(!publication.edited, "refill must keep the edit revision");
        }
    }
    assert!(
        !stream
            .published_cells(0)
            .unwrap()
            .contains(&UNRESOLVED_SLOT),
        "fine regions never refilled"
    );

    // Once the regions are back, every cell agrees with a fresh plan.
    let reference = ClipmapPlan::plan(&revision.scene, stream.clipmap().clone(), capacity).unwrap();
    for (level, expected) in reference.levels.iter().enumerate() {
        let cells = stream.published_cells(level).unwrap();
        for (cell, (&actual, &want)) in cells.iter().zip(&expected.cells).enumerate() {
            assert_ne!(actual, UNRESOLVED_SLOT, "level {level} cell {cell}");
            assert_eq!(
                actual == EMPTY_SLOT,
                want == EMPTY_SLOT,
                "level {level} cell {cell}"
            );
        }
    }
    stream.validate_published().unwrap();
}

#[test]
fn a_small_or_below_threshold_edit_stays_atomic() {
    let base = Node::sphere(2.0);
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        base_extent: 4.0,
        levels: 3,
        ..config(3)
    };
    let capacity = atlas_capacity(512);
    let plan = ClipmapPlan::plan(
        &base,
        Clipmap::around(config, Vec3::ZERO).unwrap(),
        capacity,
    )
    .unwrap();
    let mut session = EditSession::new(base).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, capacity).unwrap();
    stream.set_revision(session.freeze());
    stream.seed_bounds().unwrap();
    stream.set_progressive_edit_min_cells(Some(usize::MAX));

    let centre = Vec3::new(0.0, 1.2, 1.6);
    session.add(EditOp::Union, Node::translate(centre, Node::sphere(0.5)));
    let revision = session.freeze();
    assert!(stream.queue_revision(revision.clone()));
    stream.maybe_recenter(Vec3::ZERO).expect("edit transaction");
    let jobs = drain(
        &mut stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        4096,
    );
    assert!(jobs.iter().any(|job| job.level == 0));
    let published = stream.publish().unwrap();
    assert!(published.edited);
    let fine = stream.clipmap().level(0).unwrap();
    let target_cell = fine.brick_index(fine.brick_coords(centre).unwrap()) as usize;
    assert_ne!(
        stream.published_cells(0).unwrap()[target_cell],
        UNRESOLVED_SLOT
    );
    assert_eq!(stream.stats().progressive_edits, 0);
    assert_eq!(stream.stats().deferred_edit_cells, 0);
    stream.validate_published().unwrap();
}

#[test]
fn a_moving_edit_can_publish_on_coarse_coverage_before_the_camera_move() {
    let base = scene();
    let regional = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        ..config(2)
    };
    let capacity = atlas_capacity(512);
    let published = Clipmap::around(regional, Vec3::ZERO).unwrap();
    let plan = ClipmapPlan::plan(&base, published.clone(), capacity).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, capacity).unwrap();
    let mut session = EditSession::new(base).unwrap();
    stream.set_revision(session.freeze());
    stream.seed_bounds().unwrap();
    stream.set_prefer_edits_on_published_stack(true);

    let focus = Vec3::X * 10.0;
    stream.maybe_recenter(focus).expect("camera move");
    assert!(!stream.ready_to_publish());
    session.add(
        EditOp::SmoothUnion { k: 0.2 },
        Node::translate(Vec3::new(9.0, 0.5, 0.0), Node::sphere(0.5)),
    );
    let edit = session.freeze();
    assert!(stream.queue_revision(edit.clone()));
    stream
        .maybe_recenter(focus)
        .expect("edit takes the next turn");
    assert_eq!(stream.stats().camera_yields_for_edits, 1);
    assert_eq!(stream.pending_clipmap().unwrap(), &published);

    let jobs = drain(&mut stream, &edit.scene, &edit.list, &edit.index, 4096);
    assert!(jobs.iter().any(|job| job.level == 1));
    assert!(stream.publish().unwrap().edited);
    assert_eq!(stream.revision_number(), edit.number);
    assert_eq!(stream.clipmap(), &published);
    stream.validate_published().unwrap();

    stream.maybe_recenter(focus).expect("camera catches up");
    assert!(session.undo());
    let undo = session.freeze();
    assert!(stream.queue_revision(undo.clone()));
    assert!(stream.maybe_recenter(focus).is_none());
    assert_eq!(stream.admit_queued_edit_on_published_stack(), None);
    assert_eq!(stream.stats().camera_yields_for_edits, 1);
    assert_eq!(stream.queued_revisions(), 1);

    drain(&mut stream, &edit.scene, &edit.list, &edit.index, 4096);
    assert!(!stream.publish().unwrap().edited);
    let recentered = stream.clipmap().clone();
    assert_ne!(recentered, published);
    assert_eq!(
        stream.admit_queued_edit_on_published_stack(),
        Some(undo.number)
    );
    assert_eq!(stream.pending_clipmap().unwrap(), &recentered);
    assert_eq!(stream.revision_number(), edit.number);
    drain(&mut stream, &undo.scene, &undo.list, &undo.index, 4096);
    assert!(stream.publish().unwrap().edited);
    assert_eq!(stream.revision_number(), undo.number);
    stream.validate_published().unwrap();
}

#[test]
fn a_recenter_reuses_bricks_and_matches_a_fresh_stack() {
    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let plan = stack(Vec3::ZERO, 2);
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(64.0);

    let focus = Vec3::new(1.3, 0.4, -0.7);
    let started = stream.maybe_recenter(focus).expect("recenter");
    assert!(started.level_moves > 0);
    assert!(started.edge > 0);
    assert!(started.reused > 0);
    // A whole-window rebuild would plan every cell of every level; a recenter
    // only plans the entering band.
    let whole_windows = 2u64 * 262_144;
    assert!(started.edge < whole_windows);

    let jobs = drain(&mut stream, &scene, &list, &index, 4096);
    assert!(!jobs.is_empty());
    assert_eq!(stream.pending_bricks(), 0);
    assert!(stream.ready_to_publish());
    let published = stream.publish().expect("publish");
    assert!(published.dirty_count() > 0);

    let expected = fresh_at(focus, 2);
    for (level, expected_level) in expected.iter().enumerate() {
        let cells = stream.published_cells(level).expect("cells");
        for (cell, &occupied) in expected_level.iter().enumerate() {
            assert_eq!(
                cells[cell] != EMPTY_SLOT,
                occupied,
                "level {level} cell {cell} disagrees with a fresh plan"
            );
        }
    }
    assert_eq!(
        stream.resident_total(),
        expected
            .iter()
            .flatten()
            .filter(|occupied| **occupied)
            .count()
    );
}

#[test]
fn split_recenter_publishes_the_near_ring_before_the_outer_windows() {
    // Keep terrain across all of the changing ownership boundaries, including
    // the strip the near windows leave behind in the stationary outer ring.
    let scene = Node::intersection([
        Node::sphere(40.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ]);
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let config = config(4);
    let capacity = atlas_capacity(512);
    let initial = Clipmap::around(config, Vec3::ZERO).expect("initial clipmap");
    let focus = Vec3::new(2.6, 0.0, 0.0);
    let target = Clipmap::around(config, focus).expect("target clipmap");
    let plan = ClipmapPlan::plan(&scene, initial.clone(), capacity).expect("initial plan");
    let new_stream = || {
        ClipmapStream::from_plan(&plan, capacity)
            .expect("stream")
            .with_max_focus_step(3.0)
            .with_max_edge(160_000)
    };
    let full = new_stream().maybe_recenter(focus).expect("full recenter");
    let mut stream = new_stream();
    stream.set_split_recenter(true);
    let initial_cells: Vec<_> = (0..4)
        .map(|level| stream.published_cells(level).unwrap().to_vec())
        .collect();

    let started = stream.maybe_recenter(focus).expect("near recenter");
    assert_eq!(started.level_moves, 2);
    assert!(
        started.edge < full.edge,
        "the near commit must plan less work"
    );
    assert!(!stream.ready_to_publish());
    assert_eq!(stream.clipmap().levels(), initial.levels());

    drain(&mut stream, &scene, &list, &index, 4096);
    assert_eq!(stream.clipmap().levels(), initial.levels());
    for (level, cells) in initial_cells.iter().enumerate() {
        assert_eq!(stream.published_cells(level).unwrap(), cells);
    }
    let near = stream.publish().expect("near publication");
    assert_eq!(near.dirty_levels, [0, 1, 2]);
    assert_eq!(&stream.clipmap().levels()[..2], &target.levels()[..2]);
    assert_eq!(&stream.clipmap().levels()[2..], &initial.levels()[2..]);
    assert!(
        initial_cells[2]
            .iter()
            .zip(stream.published_cells(2).unwrap())
            .any(|(&old, &new)| old == EMPTY_SLOT && new != EMPTY_SLOT),
        "the stationary parent must fill terrain uncovered by the near move"
    );
    assert!(stream.has_deferred_camera_work(focus));

    let assert_matches_fresh = |stream: &ClipmapStream| {
        // The fresh oracle must use the actual mixed lattice after the first
        // publication. A centered build would assign different shell cells.
        let fresh =
            ClipmapPlan::plan(&scene, stream.clipmap().clone(), capacity).expect("fresh plan");
        for (level, expected) in fresh.levels.iter().enumerate() {
            let cells = stream.published_cells(level).expect("published grid");
            for (cell, (&actual, &expected)) in cells.iter().zip(&expected.cells).enumerate() {
                assert_eq!(
                    actual != EMPTY_SLOT,
                    expected != EMPTY_SLOT,
                    "level {level} cell {cell} disagrees with the fresh lattice"
                );
            }
        }
        stream.validate_published().expect("valid published slots");
    };
    assert_matches_fresh(&stream);

    for _ in 0..4 {
        if !stream.has_deferred_camera_work(focus) {
            break;
        }
        stream.maybe_recenter(focus).expect("deferred recenter");
        drain(&mut stream, &scene, &list, &index, 4096);
        stream.publish().expect("outer publication");
        assert_matches_fresh(&stream);
    }
    assert!(!stream.has_deferred_camera_work(focus));
    assert_eq!(stream.clipmap().levels(), target.levels());
}

#[test]
fn split_recenter_keeps_large_unseparable_moves_atomic() {
    let plan = stack(Vec3::ZERO, 4);
    let focus = Vec3::new(24.0, 0.0, 0.0);
    let target = Clipmap::around(config(4), focus).expect("target clipmap");
    let near = plan.clipmap.level(1).unwrap().aabb();
    let outer = plan.clipmap.level(2).unwrap().aabb();
    let target_near = target.level(1).unwrap().aabb();
    let target_outer = target.level(2).unwrap().aabb();
    assert!(!outer.contains(target_near.max));
    assert!(!target_outer.contains(near.min));

    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(24.0)
        .with_max_edge(4 * (BRICK_GRID as usize).pow(3));
    stream.set_split_recenter(true);
    let started = stream.maybe_recenter(focus).expect("full recenter");
    assert_eq!(started.level_moves, 4);
    assert_eq!(stream.pending_clipmap().unwrap().levels(), target.levels());
    assert_eq!(stream.clipmap().levels(), plan.clipmap.levels());
}

fn latest_camera_stream(plan: &ClipmapPlan) -> ClipmapStream {
    let mut stream = ClipmapStream::from_plan(plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(2.0)
        .with_max_edge(160_000);
    stream.set_latest_camera(true);
    stream
}

fn stage_camera_bricks(
    stream: &mut ClipmapStream,
    scene: &Node,
    list: &EditList,
    index: &EditIndex,
) -> Vec<StreamJob> {
    for _ in 0..32 {
        let jobs = stream
            .plan_pending(scene, list, index, view(), 4096)
            .expect("plan camera work");
        if !jobs.is_empty() {
            stream.acknowledge(&jobs).expect("submit camera work");
            assert!(stream.pending_bricks() > 0, "fixture needs unfinished work");
            return jobs;
        }
    }
    panic!("fixture needs baked camera bricks");
}

fn assert_camera_lattice_matches_fresh(stream: &ClipmapStream, scene: &Node) {
    let fresh = ClipmapPlan::plan(scene, stream.clipmap().clone(), stream.atlas_capacity())
        .expect("fresh plan");
    for (level, expected) in fresh.levels.iter().enumerate() {
        assert!(
            stream
                .published_cells(level)
                .unwrap()
                .iter()
                .zip(&expected.cells)
                .all(|(&actual, &expected)| (actual == EMPTY_SLOT) == (expected == EMPTY_SLOT)),
            "level {level} occupancy differs from a fresh plan"
        );
    }
    stream.validate_published().expect("valid published slots");
}

#[test]
fn latest_camera_reverses_unfinished_work_and_keeps_the_published_grid() {
    let plan = stack(Vec3::ZERO, 2);
    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let mut stream = latest_camera_stream(&plan);
    let original_cells: Vec<_> = (0..stream.level_count())
        .map(|level| stream.published_cells(level).unwrap().to_vec())
        .collect();
    let first_focus = Vec3::X * 1.5;
    let reverse = -Vec3::X * 2.0;

    stream.maybe_recenter(first_focus).expect("first recenter");
    let stale = stage_camera_bricks(&mut stream, &scene, &list, &index);
    assert!(
        stream
            .maybe_recenter(first_focus + Vec3::X * 0.125)
            .is_none()
    );
    assert_eq!(stream.stats().camera_retargets, 0);
    assert_eq!(stream.pending_clipmap().unwrap().focus(), first_focus);

    stream
        .maybe_recenter(reverse)
        .expect("replacement recenter");
    assert_eq!(stream.stats().camera_retargets, 1);
    assert_eq!(stream.pending_clipmap().unwrap().focus(), reverse);
    assert_eq!(stream.clipmap(), &plan.clipmap);
    assert!(stream.atlas_stats().retired > 0);
    for (level, cells) in original_cells.iter().enumerate() {
        assert_eq!(stream.published_cells(level).unwrap(), cells);
    }

    // The replacement gets a chance to finish even if the camera crosses
    // back again before the replacement has baked its first batch.
    assert!(stream.maybe_recenter(first_focus).is_none());
    assert_eq!(stream.stats().camera_retargets, 1);
    assert_eq!(stream.pending_clipmap().unwrap().focus(), reverse);

    drain(&mut stream, &scene, &list, &index, 4096);
    let published = stream.publish().expect("publish retargeted camera");
    assert!(
        stale
            .iter()
            .all(|job| !published.baked_slots.contains(&job.slot))
    );
    assert_camera_lattice_matches_fresh(&stream, &scene);
}

#[test]
fn latest_camera_retains_acknowledged_bricks_that_the_new_target_needs() {
    let plan = stack(Vec3::ZERO, 2);
    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let mut stream = latest_camera_stream(&plan);
    let first_focus = Vec3::X * 1.5;
    let advanced = Vec3::X * 5.5;
    let mut from_scratch = latest_camera_stream(&plan);
    let full_edge = from_scratch
        .maybe_recenter(advanced)
        .expect("recenter without staged work")
        .edge;

    stream.maybe_recenter(first_focus).expect("first recenter");
    let staged = stage_camera_bricks(&mut stream, &scene, &list, &index);
    let replacement = stream.maybe_recenter(advanced).expect("latest recenter");
    assert_eq!(stream.stats().camera_retargets, 1);
    let retained = stream.stats().camera_retained_bricks as usize;
    assert!(
        retained > 0,
        "the old entering band overlaps the new target"
    );
    assert!(
        replacement.edge + (retained as u64) < full_edge,
        "the scheduler also retains checked empty cells"
    );
    assert_eq!(stream.clipmap(), &plan.clipmap);
    let target = stream.pending_clipmap().unwrap().focus();
    assert!(target.x > 2.0 && target.x <= advanced.x);

    let baked = drain(&mut stream, &scene, &list, &index, 4096);
    let published = stream.publish().expect("publish retargeted camera");
    let reused: Vec<_> = staged
        .iter()
        .filter(|job| published.baked_slots.contains(&job.slot))
        .collect();
    assert_eq!(reused.len(), retained);
    assert!(
        reused
            .iter()
            .all(|job| !baked.iter().any(|new| new.slot == job.slot))
    );
    assert_camera_lattice_matches_fresh(&stream, &scene);
}

#[test]
fn latest_camera_shrinks_a_diagonal_recenter_to_the_edge_budget() {
    let plan = stack(Vec3::ZERO, 3);
    let mut stream = latest_camera_stream(&plan);
    let cap = 30_000;
    stream.set_max_edge(cap);
    let eye = Vec3::splat(5.0);

    let update = stream
        .maybe_recenter(eye)
        .expect("bounded diagonal recenter");
    assert!(update.edge <= cap as u64);
    assert_eq!(stream.stats().skipped, 0);
    let target = stream.pending_clipmap().unwrap().focus();
    assert!(target.length() < 2.0);
    assert!(target.dot(eye) > 0.0);
}

#[test]
fn latest_camera_preserves_in_flight_and_queued_edit_order() {
    let plan = stack(Vec3::ZERO, 2);
    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let mut stream = latest_camera_stream(&plan);
    stream.set_combine_edit_limit(usize::MAX);
    let mut edits = EditSession::new(scene.clone()).expect("edit session");
    stream.set_revision(edits.freeze());
    edits.add(EditOp::Union, Node::translate(Vec3::Y, Node::sphere(0.5)));
    let first = edits.freeze();
    edits.add(EditOp::Subtract, Node::sphere(0.75));
    let second = edits.freeze();
    assert!(stream.queue_revision(first.clone()));
    assert!(stream.queue_revision(second.clone()));

    stream
        .maybe_recenter(Vec3::X * 1.5)
        .expect("combined edit and recenter");
    assert_eq!(stream.pending_revision().unwrap().number, first.number);
    let reverse = -Vec3::X * 2.0;
    assert!(stream.maybe_recenter(reverse).is_none());
    assert_eq!(stream.stats().camera_retargets, 0);
    assert_eq!(stream.pending_revision().unwrap().number, first.number);
    assert_eq!(stream.next_queued_revision().unwrap().number, second.number);

    drain(&mut stream, &scene, &list, &index, 4096);
    assert_eq!(stream.publish().unwrap().revision, first.number);
    stream.maybe_recenter(reverse).expect("second edit");
    drain(&mut stream, &scene, &list, &index, 4096);
    assert_eq!(stream.publish().unwrap().revision, second.number);
    assert_camera_lattice_matches_fresh(&stream, &second.scene);
}

#[test]
fn moving_away_and_back_retires_and_reuses_without_slot_collisions() {
    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let plan = stack(Vec3::ZERO, 2);
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(64.0);

    for focus in [
        Vec3::new(0.6, 0.0, 0.0),
        Vec3::new(-0.6, 0.0, 0.0),
        Vec3::ZERO,
    ] {
        let t0 = std::time::Instant::now();
        assert!(
            stream.maybe_recenter(focus).is_some(),
            "no update for {focus:?}"
        );
        eprintln!(
            "maybe_recenter {focus:?}: {:?} edge={}",
            t0.elapsed(),
            stream.pending_bricks()
        );
        let t1 = std::time::Instant::now();
        drain(&mut stream, &scene, &list, &index, 2048);
        eprintln!("drain: {:?}", t1.elapsed());
        let t2 = std::time::Instant::now();
        // Publish twice so the allocator's two-epoch retire delay can release.
        stream.publish().expect("publish");
        stream.publish().expect("idle publish");
        eprintln!("publish: {:?}", t2.elapsed());
        let t3 = std::time::Instant::now();
        let expected = fresh_at(focus, 2);
        eprintln!("fresh: {:?}", t3.elapsed());
        for (level, expected_level) in expected.iter().enumerate() {
            let cells = stream.published_cells(level).expect("cells");
            for (cell, &occupied) in expected_level.iter().enumerate() {
                assert_eq!(
                    cells[cell] != EMPTY_SLOT,
                    occupied,
                    "level {level} cell {cell} after returning to {focus:?}"
                );
            }
        }
        // Slots are unique across the resident sets of every level.
        let mut seen = std::collections::BTreeSet::new();
        for level in 0..2 {
            for slot in stream.published_cells(level).unwrap() {
                if *slot != EMPTY_SLOT {
                    assert!(seen.insert(*slot), "slot {slot} appears twice");
                }
            }
        }
    }
}

#[test]
fn hysteresis_and_budget_bound_the_edge_work() {
    let plan = stack(Vec3::ZERO, 2);
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(64.0);
    assert!(stream.maybe_recenter(Vec3::new(0.1, 0.0, 0.0)).is_none());
    let started = stream
        .maybe_recenter(Vec3::new(0.6, 0.0, 0.0))
        .expect("recenter");
    assert!(stream.has_pending_update());
    assert!(stream.pending_bricks() > 0);

    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let before = stream.pending_bricks();
    let first = stream
        .plan_pending(&scene, &list, &index, view(), 16)
        .expect("plan");
    assert!(first.len() <= 16);
    assert!(stream.pending_bricks() < before);
    // A whole update cannot start while this one is in flight.
    assert!(stream.maybe_recenter(Vec3::new(2.0, 0.0, 0.0)).is_none());
    let _ = started;
}

#[test]
fn a_jump_beyond_the_edge_cap_keeps_the_published_stack() {
    let plan = stack(Vec3::ZERO, 2);
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(64.0);
    assert!(stream.maybe_recenter(Vec3::new(500.0, 0.0, 0.0)).is_none());
    assert!(!stream.has_pending_update());
    assert_eq!(stream.clipmap().focus(), Vec3::ZERO);
    assert_eq!(stream.pending_bricks(), 0);

    // The same stream still accepts a normal step once the camera slows.
    assert!(stream.maybe_recenter(Vec3::new(0.6, 0.0, 0.0)).is_some());
}

#[test]
fn a_stopped_camera_keeps_requesting_work_through_edge_cap_skips() {
    let plan = stack(Vec3::ZERO, 2);
    let eye = Vec3::X;
    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    for latest in [false, true] {
        let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
            .expect("stream")
            // Even one entering slab exceeds this cap.
            .with_max_edge(1024);
        stream.set_latest_camera(latest);
        stream.set_force_after_skips(3);
        for _ in 0..2 {
            assert!(stream.maybe_recenter(eye).is_none());
            assert_eq!(stream.pending_bricks(), 0);
            assert!(stream.has_deferred_camera_work(eye));
            assert_eq!(stream.clipmap(), &plan.clipmap);
            stream.tick();
        }
        stream.maybe_recenter(eye).expect("forced catch-up");
        assert_eq!(stream.stats().forced, 1);
        drain(&mut stream, &scene, &list, &index, 4096);
        assert_eq!(stream.clipmap(), &plan.clipmap);
        stream.publish().expect("publish recovered coverage");
        assert_eq!(stream.clipmap().focus(), eye);
        assert!(!stream.has_deferred_camera_work(eye));
        assert_camera_lattice_matches_fresh(&stream, &scene);
    }
}

#[test]
fn a_far_camera_keeps_taking_near_turns_when_the_outer_band_exceeds_the_cap() {
    let start = Vec3::new(0.0, 1.7, 12.0);
    let direction = (Vec3::new(0.0, 8.0, -30.0) - start).normalize();
    let eye = start + direction * 48.0;
    let plan = stack(start, 9);
    let scene = scene();
    let list = EditList::from_node(&scene).expect("edit list");
    let index = EditIndex::build(&list);
    let mut stream = ClipmapStream::from_plan(&plan, atlas_capacity(512))
        .expect("stream")
        .with_max_focus_step(1.0);
    stream.set_latest_camera(true);

    for turn in 0..10 {
        let started = stream.maybe_recenter(eye).expect("budgeted catch-up");
        assert!(started.edge <= 60_000, "turn {turn} exceeded the cap");
        drain(&mut stream, &scene, &list, &index, 4096);
        stream.publish().expect("publish recovered coverage");
    }
    assert_eq!(stream.stats().skipped, 0);
    assert!((eye - stream.clipmap().focus()).length() < 40.0);
}

#[test]
fn one_camera_check_can_clear_a_large_surface_free_region() {
    let scene = Node::translate(Vec3::splat(1000.0), Node::sphere(1.0));
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let clipmap = Clipmap::around(config(1), Vec3::ZERO).unwrap();
    let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512)).unwrap();
    let clock = &sdf_platform_native::NATIVE;
    let mut stream =
        ClipmapStream::from_plan_with_platform(&plan, atlas_capacity(512), clock).unwrap();
    stream.set_camera_work_budget(true);
    stream
        .maybe_recenter(Vec3::X * 0.25)
        .expect("camera update");
    let before = stream.pending_bricks();
    let plan = |stream: &mut ClipmapStream, deadline| {
        stream
            .plan_pending_with_budget(
                &scene,
                &list,
                &index,
                view(),
                PlanBudget::CameraWork {
                    checks: 1,
                    deadline: Some(deadline),
                },
                None,
            )
            .unwrap()
    };
    assert!(plan(&mut stream, clock.now()).is_empty());
    assert_eq!(stream.pending_bricks(), before);
    assert!(plan(&mut stream, clock.now() + Duration::from_secs(1)).is_empty());
    assert_eq!(before - stream.pending_bricks(), 1024);
    assert!(!stream.ready_to_publish());
    assert_eq!(stream.clipmap().focus(), Vec3::ZERO);
}

#[test]
fn a_sprint_redirects_an_unfinished_camera_scan_to_the_eye() {
    let scene = Node::intersection([Node::sphere(40.0), Node::plane(Vec3::Y, 0.0)]);
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let clipmap = Clipmap::around(config(4), Vec3::ZERO).unwrap();
    let plan = ClipmapPlan::plan(&scene, clipmap.clone(), atlas_capacity(512)).unwrap();
    let mut stream = latest_camera_stream(&plan);
    stream.set_camera_work_budget(true);
    stream.set_max_edge(60_000);
    stream.maybe_recenter(Vec3::X * 1.5).expect("near update");
    let stage = |stream: &mut ClipmapStream| {
        let jobs = stream
            .plan_pending_with_budget(
                &scene,
                &list,
                &index,
                view(),
                PlanBudget::CameraWork {
                    checks: 256,
                    deadline: None,
                },
                None,
            )
            .unwrap();
        stream.acknowledge(&jobs).unwrap();
        jobs.len()
    };
    assert!((0..32).any(|_| stage(&mut stream) > 0));
    assert!(!stream.ready_to_publish());

    let first_anchor = Vec3::X * 24.0;
    let started = stream
        .maybe_recenter(first_anchor)
        .expect("redirect to the eye");
    assert!(started.edge > 60_000);
    assert_eq!(stream.stats().camera_retargets, 1);
    let pending = stream.pending_clipmap().unwrap();
    assert_eq!(pending.focus(), first_anchor);
    assert_eq!(pending.level(3), clipmap.level(3));
    assert_eq!(stream.clipmap(), &clipmap);
    stage(&mut stream);

    let eye = Vec3::X * 36.0;
    stream
        .maybe_recenter(eye)
        .expect("discard obsolete fine window");
    assert_eq!(stream.stats().camera_retargets, 2);
    assert_eq!(stream.pending_clipmap().unwrap().focus(), eye);
    assert_eq!(stream.clipmap(), &clipmap);
    assert!((0..3000).any(|_| {
        stage(&mut stream);
        stream.ready_to_publish()
    }));
    stream.publish().expect("publish at the eye");
    assert_eq!(stream.clipmap().focus(), eye);
    assert_camera_lattice_matches_fresh(&stream, &scene);
}
