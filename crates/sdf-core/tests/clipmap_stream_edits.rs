//! Phase 8 stream transactions: ordered edits, copy-on-write, the outside-AABB
//! proof, acknowledgement gating, and failure rollback.
//!
//! The stream does not bake on the CPU, so these tests check the two things it
//! owns: which bricks were scheduled for a rebake, and that the published
//! pointer grid matches a fresh full plan of the target revision. A brick whose
//! exact CPU bake would change but was not scheduled is a proof hole.

use std::sync::Arc;

use sdf_core::animation_workload::CapsuleSample;
use sdf_core::brickmap::{BRICK_GRID, EMPTY_SLOT};
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::clipmap_stream::{ClipmapStream, PlanBudget, StreamJob, StreamView, UNRESOLVED_SLOT};
use sdf_core::platform::{Clock, Platform, SERIAL};
use sdf_core::revision::{ChangeKind, EditSession, RevisionRef, RevisionScope, SceneRevision};
use sdf_core::{
    BrickBake, BrickmapDomain, EditIndex, EditList, EditOp, Node, Vec3, Warp, active_edits,
    bake_brick,
};

fn config(levels: u32, base_extent: f64) -> ClipmapConfig {
    ClipmapConfig {
        base_extent,
        levels,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    }
}

fn view() -> StreamView {
    StreamView::new(
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, -1.0),
        45.0_f64.to_radians(),
        1.0,
    )
}

fn initial_revision(scene: &Node) -> RevisionRef {
    let list = EditList::from_node(scene).expect("flatten");
    Arc::new(SceneRevision::from_list(0, list))
}

fn stream_at(scene: &Node, focus: Vec3, levels: u32, base_extent: f64) -> ClipmapStream {
    stream_at_with_platform(scene, focus, levels, base_extent, &SERIAL)
}

fn stream_at_with_platform(
    scene: &Node,
    focus: Vec3,
    levels: u32,
    base_extent: f64,
    platform: &'static dyn Platform,
) -> ClipmapStream {
    let clipmap = Clipmap::around(config(levels, base_extent), focus).expect("clipmap");
    let plan = ClipmapPlan::plan(scene, clipmap, atlas_capacity(512)).expect("plan");
    let mut stream = ClipmapStream::from_plan_with_platform(&plan, atlas_capacity(512), platform)
        .expect("stream")
        .with_max_focus_step(64.0);
    stream.set_revision(initial_revision(scene));
    stream.seed_bounds().expect("seed bounds");
    stream
}

/// Plan and acknowledge every queued cell; return the jobs.
fn drain(
    stream: &mut ClipmapStream,
    scene: &Node,
    list: &EditList,
    index: &EditIndex,
    budget: usize,
) -> Vec<StreamJob> {
    let mut jobs = Vec::new();
    for _ in 0..100_000 {
        if stream.pending_bricks() == 0 {
            return jobs;
        }
        let before = stream.pending_bricks();
        let batch = stream
            .plan_pending(scene, list, index, view(), budget)
            .expect("plan pending");
        stream.acknowledge(&batch).expect("acknowledge");
        jobs.extend(batch);
        assert!(
            stream.pending_bricks() < before,
            "plan_pending made no progress with {before} cells queued"
        );
    }
    panic!("stream never drained");
}

fn scheduled(jobs: &[StreamJob]) -> Vec<(u32, u32)> {
    jobs.iter().map(|job| (job.level, job.cell)).collect()
}

fn fresh_occupancy(scene: &Node, focus: Vec3, levels: u32, base_extent: f64) -> Vec<Vec<bool>> {
    let clipmap = Clipmap::around(config(levels, base_extent), focus).expect("clipmap");
    let plan = ClipmapPlan::plan(scene, clipmap, atlas_capacity(512)).expect("fresh plan");
    plan.levels
        .iter()
        .map(|level| level.cells.iter().map(|slot| *slot != EMPTY_SLOT).collect())
        .collect()
}

fn assert_matches_fresh(stream: &ClipmapStream, scene: &Node, levels: u32, base_extent: f64) {
    let focus = stream.clipmap().focus();
    let expected = fresh_occupancy(scene, focus, levels, base_extent);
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
    stream.validate_published().expect("published invariants");
}

fn cpu_bake(list: &EditList, domain: &BrickmapDomain, cell: u32) -> Option<BrickBake> {
    let index = EditIndex::build(list);
    let active = active_edits(list, &index, domain, cell);
    let baked = bake_brick(list, &active, domain, cell);
    (!baked.is_empty()).then_some(baked)
}

/// Start an edit revision on a published stream and publish it. Returns the
/// level/cell pairs that were scheduled for a rebake.
fn apply_revision(
    stream: &mut ClipmapStream,
    revision: &RevisionRef,
    budget: usize,
) -> Vec<(u32, u32)> {
    assert!(stream.queue_revision(revision.clone()));
    let focus = stream.clipmap().focus();
    stream.maybe_recenter(focus).expect("edit transaction");
    let jobs = drain(
        stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        budget,
    );
    assert!(stream.ready_to_publish(), "edit transaction not ready");
    let published = stream.publish().expect("publish edit");
    assert!(published.edited);
    scheduled(&jobs)
}

#[test]
fn edit_planning_schedules_the_same_bricks_with_or_without_workers() {
    // The edit-planning worker splits its occupancy descent across threads. The
    // split is scheduling only: the same cells, levels, and active lists must be
    // scheduled, in the same deterministic order.
    let scene = Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ]);
    let mut session = EditSession::new(scene.clone()).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(1.0, 0.5, 1.0), Node::sphere(0.4)),
    );
    let revision = session.freeze();

    struct ClockOnly;
    impl Platform for ClockOnly {
        fn clock(&self) -> Option<&dyn Clock> {
            Some(&sdf_platform_native::NATIVE)
        }
    }

    type Schedule = Vec<(u32, u32, Vec<u32>)>;
    let schedule = |platform: &'static dyn Platform, threads, cells, external| -> Schedule {
        let mut stream = stream_at_with_platform(&scene, Vec3::ZERO, 2, 16.0, platform);
        stream.set_edit_worker_threads(threads);
        assert!(stream.queue_revision(revision.clone()));
        stream.maybe_recenter(Vec3::ZERO).expect("edit transaction");
        if external {
            stream.set_external_edit_planning(true);
            let request = stream.take_edit_plan_request().expect("worker request");
            assert!(stream.waiting_for_edit_plan());
            assert!(stream.take_edit_plan_request().is_none());
            assert!(!stream.complete_edit_plan(revision.number + 1, Vec::new()));
            let mut worker = sdf_core::clipmap_stream::edit_planning::EditPlanner::default();
            let bricks = worker.plan(request).expect("worker plan");
            assert!(stream.complete_edit_plan(revision.number, bricks));
            assert!(!stream.waiting_for_edit_plan());
            // A worker can exit after returning a valid plan.
            stream.set_external_edit_planning(false);
        }
        let mut jobs: Vec<StreamJob> = Vec::new();
        for turn in 0..4000 {
            if stream.ready_to_publish() {
                break;
            }
            let deadline = stream
                .clock()
                .map(|clock| clock.now() + std::time::Duration::from_millis(20));
            let batch = stream
                .plan_pending_with_budget(
                    &scene,
                    &revision.list,
                    &revision.index,
                    view(),
                    PlanBudget::EditWork { cells, deadline },
                    None,
                )
                .expect("plan pending");
            stream.acknowledge(&batch).expect("acknowledge");
            if cells == 1 {
                assert!(batch.len() <= 1);
                if turn == 0 {
                    assert!(!stream.ready_to_publish());
                    assert!(stream.take_edit_worker_report().is_none());
                }
            } else if batch.is_empty() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            jobs.extend(batch);
        }
        assert!(stream.ready_to_publish(), "edit transaction never drained");
        let report = stream.take_edit_worker_report();
        if threads > 1 {
            assert!(report.expect("parallel worker ran").timings.threads > 1);
        } else if platform.executor().is_some() {
            assert_eq!(report.expect("serial worker ran").timings.threads, 1);
        } else {
            assert!(report.is_none());
        }
        stream.publish().expect("publish edit");
        let mut scheduled: Vec<(u32, u32, Vec<u32>)> = jobs
            .into_iter()
            .map(|job| (job.level, job.cell, job.active))
            .collect();
        scheduled.sort_unstable();
        scheduled
    };

    let serial = schedule(&sdf_platform_native::NATIVE, 1, 512, false);
    let parallel = schedule(&sdf_platform_native::NATIVE, 4, 512, false);
    let cooperative = schedule(&ClockOnly, 1, 1, false);
    let count_only = schedule(&SERIAL, 1, 1, false);
    let external = schedule(&ClockOnly, 1, 512, true);
    assert!(!serial.is_empty(), "the edit dirtied nothing");
    assert_eq!(parallel, serial, "the parallel worker changed the schedule");
    assert_eq!(external, serial, "the external worker changed the schedule");
    assert_eq!(
        cooperative, serial,
        "cooperative planning changed the schedule"
    );
    assert_eq!(
        count_only, serial,
        "count-only planning changed the schedule"
    );
}

#[test]
fn occupancy_hints_keep_the_edit_schedule() {
    // A union or subtraction whose solid closes a whole target brick proves
    // that brick empty. Both proofs must schedule exactly the same bricks as
    // the serial path.
    use sdf_core::clipmap_stream::edit_planning::{EditPlanner, KnownOccupancy};

    struct ClockOnly;
    impl Platform for ClockOnly {
        fn clock(&self) -> Option<&dyn Clock> {
            Some(&sdf_platform_native::NATIVE)
        }
    }

    let scene = Node::sphere(1.0);
    for (op, expected) in [
        (EditOp::Union, KnownOccupancy::Empty),
        (EditOp::Subtract, KnownOccupancy::Empty),
    ] {
        let mut session = EditSession::new(scene.clone()).expect("session");
        session.add(
            op,
            Node::translate(Vec3::new(1.0, 0.0, 0.0), Node::sphere(0.5)),
        );
        let revision = session.freeze();
        type Schedule = Vec<(u32, u32, Vec<u32>)>;
        let run = |external: bool| -> Schedule {
            let mut stream = stream_at_with_platform(&scene, Vec3::ZERO, 2, 4.0, &ClockOnly);
            assert!(stream.queue_revision(revision.clone()));
            stream.maybe_recenter(Vec3::ZERO).expect("edit transaction");
            if external {
                stream.set_external_edit_planning(true);
                let request = stream.take_edit_plan_request().expect("worker request");
                assert_eq!(request.known, expected, "op {op:?}");
                let known: usize = request
                    .targets
                    .iter()
                    .map(|target| target.known.len())
                    .sum();
                assert!(known > 0, "op {op:?} produced no known occupancy cells");
                let mut worker = EditPlanner::default();
                let bricks = worker.plan(request).expect("worker plan");
                assert!(stream.complete_edit_plan(revision.number, bricks));
                stream.set_external_edit_planning(false);
            }
            let jobs = drain(
                &mut stream,
                &revision.scene,
                &revision.list,
                &revision.index,
                512,
            );
            assert!(stream.ready_to_publish());
            stream.publish().expect("publish edit");
            let mut schedule: Schedule = jobs
                .into_iter()
                .map(|job| (job.level, job.cell, job.active))
                .collect();
            schedule.sort_unstable();
            schedule
        };
        let serial = run(false);
        let external = run(true);
        assert!(!serial.is_empty(), "op {op:?} scheduled nothing");
        assert_eq!(
            external, serial,
            "occupancy hints changed the schedule for {op:?}"
        );
    }
}

#[test]
fn a_local_add_rebakes_only_its_region_and_matches_a_fresh_plan() {
    let scene = Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ]);
    let mut stream = stream_at(&scene, Vec3::ZERO, 2, 16.0);
    let initial_cells: Vec<Vec<u32>> = (0..2)
        .map(|level| stream.published_cells(level).unwrap().to_vec())
        .collect();

    let mut session = EditSession::new(scene.clone()).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(1.0, 0.5, 1.0), Node::sphere(0.4)),
    );
    let revision = session.freeze();
    assert_eq!(
        revision.scope,
        RevisionScope::Local,
        "a trailing hard add is a local revision"
    );
    let cells = apply_revision(&mut stream, &revision, 512);
    assert!(!cells.is_empty(), "the add dirtied no brick");
    assert!(
        cells.len() < 2 * 262_144 / 4,
        "a local add scheduled {} cells",
        cells.len()
    );

    assert_matches_fresh(&stream, &revision.scene, 2, 16.0);
    // Unaffected, far-away bricks keep their slots.
    let far = 20_000usize;
    if initial_cells[0][far] != EMPTY_SLOT {
        assert_eq!(
            stream.published_cells(0).unwrap()[far],
            initial_cells[0][far],
            "a far brick was needlessly replaced"
        );
    }
}

#[test]
fn a_retained_brick_whose_field_changes_outside_the_edit_box_is_rebaked() {
    // Same fixture as `edit_revision_reference`: the added sphere's box misses
    // the brick's pruning domain, but it becomes the nearest surface at the
    // brick's far corner, so the stored R8 scale changes.
    let base = Node::sphere(0.2);
    let mut stream = stream_at(&base, Vec3::ZERO, 1, 64.0);
    let level = *stream.clipmap().level(0).expect("level");
    let domain = level.domain().expect("domain");
    let cell = domain.index(32, 32, 32);
    let before_slot = stream.published_cells(0).unwrap()[cell as usize];
    assert_ne!(before_slot, EMPTY_SLOT, "fixture brick must be resident");
    let old_list = EditList::from_node(&base).expect("old list");
    let before_bake = cpu_bake(&old_list, &domain, cell).expect("initial bake");

    let mut session = EditSession::new(base).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(1.9, 1.0, 1.0), Node::sphere(0.1)),
    );
    let revision = session.freeze();
    assert_eq!(revision.scope, RevisionScope::Local);
    let after_bake = cpu_bake(&revision.list, &domain, cell).expect("new bake");
    assert_ne!(
        before_bake, after_bake,
        "the fixture must actually change the retained brick"
    );
    let scheduled_cells = apply_revision(&mut stream, &revision, 256);
    assert!(
        scheduled_cells.contains(&(0, cell)),
        "the outside-AABB change was not scheduled"
    );
    let after_slot = stream.published_cells(0).unwrap()[cell as usize];
    assert_ne!(
        after_slot, before_slot,
        "the changed brick must get a copy-on-write slot"
    );
    assert_matches_fresh(&stream, &revision.scene, 1, 64.0);
}

#[test]
fn a_released_stroke_defers_fine_cells_and_tracks_them_until_refilled() {
    let scene = Node::sphere(0.65);
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        ..config(3, 4.)
    };
    let clipmap = Clipmap::around(config, Vec3::ZERO).unwrap();
    let capacity = atlas_capacity(512);
    let plan = ClipmapPlan::plan(&scene, clipmap, capacity).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, capacity).unwrap();
    stream.set_revision(initial_revision(&scene));
    stream.seed_bounds().unwrap();
    stream.set_progressive_edit_min_cells(Some(1));
    let mut session = EditSession::new(scene).unwrap();
    for i in -3..=3 {
        session.add(
            EditOp::SmoothUnion { k: 0.06 },
            Node::translate(Vec3::new(i as f64 * 0.04, 0., 0.65), Node::sphere(0.12)),
        );
    }
    let target = session.freeze();
    assert!(stream.queue_revision(target.clone()));
    let stats = stream.maybe_recenter(Vec3::ZERO).unwrap();
    assert!(stats.deferred_edit_cells > 0);
    let jobs = drain(
        &mut stream,
        &target.scene,
        &target.list,
        &target.index,
        4096,
    );
    assert!(!jobs.is_empty() && jobs.iter().all(|job| job.level > 0));
    assert!(stream.publish().unwrap().edited);
    assert!(stream.dab_refill_pending(&[]));
    assert!(!stream.model_refill_pending());
    assert!(!stream.deformation_refill_pending());
    for _ in 0..256 {
        if !stream.dab_refill_pending(&[]) {
            break;
        }
        stream.update_camera(view(), Vec3::ZERO);
        drain(
            &mut stream,
            &target.scene,
            &target.list,
            &target.index,
            4096,
        );
        if stream.ready_to_publish() {
            stream.publish().unwrap();
        }
    }
    assert!(!stream.dab_refill_pending(&[]));
    stream.validate_published().unwrap();
}

#[test]
fn progressive_model_publication_can_move_again_after_fine_refill() {
    let scene = Node::sphere(0.65);
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        ..config(3, 4.)
    };
    let clipmap = Clipmap::around(config, Vec3::ZERO).unwrap();
    let capacity = atlas_capacity(512);
    let plan = ClipmapPlan::plan(&scene, clipmap, capacity).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, capacity).unwrap();
    stream.set_revision(initial_revision(&scene));
    stream.seed_bounds().unwrap();
    stream.set_progressive_edit_min_cells(Some(1));
    let mut session = EditSession::new(scene.clone())
        .unwrap()
        .rebased(EditList::new(Node::translate(Vec3::X * 0.25, scene)));
    let target = session.freeze();
    assert!(stream.queue_revision(target.clone()));
    stream.maybe_recenter(Vec3::ZERO).unwrap();
    drain(
        &mut stream,
        &target.scene,
        &target.list,
        &target.index,
        4096,
    );
    assert!(stream.publish().unwrap().edited);
    assert!(stream.model_refill_pending());
    assert!(!stream.deformation_refill_pending());
    for _ in 0..256 {
        if !stream.model_refill_pending() {
            break;
        }
        stream.update_camera(view(), Vec3::ZERO);
        drain(
            &mut stream,
            &target.scene,
            &target.list,
            &target.index,
            4096,
        );
        if stream.ready_to_publish() {
            stream.publish().unwrap();
        }
    }
    assert!(!stream.model_refill_pending());

    // Simulate a full fine atlas. The coarse replacement fits, but there
    // are no spare slots above the reserve to duplicate deferred L0.
    let available = stream.allocator_mut().available();
    stream.set_edit_headroom(available);
    let mut again = session.rebased(EditList::new(Node::sphere(0.65)));
    let second = again.freeze();
    assert!(stream.queue_revision(second.clone()));
    let stats = stream.maybe_recenter(Vec3::ZERO).unwrap();
    assert!(stats.deferred_edit_cells > 0);
    let jobs = drain(
        &mut stream,
        &second.scene,
        &second.list,
        &second.index,
        4096,
    );
    assert!(!jobs.is_empty() && jobs.iter().all(|job| job.level > 0));
    assert!(stream.publish().unwrap().edited);
    stream.validate_published().unwrap();
    assert!(stream.model_refill_pending());
    // Retirement is fenced. No slot is made reusable before its epoch.
    let allocator = stream.allocator_mut();
    assert!(allocator.available() + allocator.retired() >= available);
}

#[test]
fn mirrored_local_sculpt_rebakes_both_copies_and_preserves_a_world_dab() {
    use sdf_core::model::{LocalEdit, Model};
    let model = Model::from_json(
        r#"{"version":1,"parts":[
        {"id":"pair","shape":"sphere","radius":0.65,"center":[1,0,0],"mirror":"x"}
    ]}"#,
    )
    .unwrap();
    let base = model.compile().unwrap();
    let mut session = EditSession::from_edit_list(base.clone());
    let mut stream = stream_at(&base.to_node(), Vec3::ZERO, 1, 8.);
    let handle = session.add(
        EditOp::Union,
        Node::translate(-Vec3::Y * 2., Node::sphere(0.3)),
    );
    apply_revision(&mut stream, &session.freeze(), 256);
    let layer = LocalEdit::dab(
        Vec3::Y * 0.65,
        0.28,
        EditOp::SmoothUnion { k: 0.06 },
        Default::default(),
    );
    let region = model.sculpt_target("pair").unwrap().bounds(&layer);
    let next = model.sculpted("pair", &[layer]).unwrap();
    for list in [next.compile().unwrap(), base] {
        session = session.rebased_region(list, Some(region));
        let revision = session.freeze();
        assert_eq!(revision.authored, [handle]);
        assert_eq!(revision.scope, RevisionScope::Local);
        assert_eq!(revision.changes[0].new_aabb, Some(region));
        assert!(!apply_revision(&mut stream, &revision, 256).is_empty());
        assert_matches_fresh(&stream, &revision.scene, 1, 8.);
    }
}

#[test]
fn sliced_model_proofs_match_serial_work_and_can_be_cancelled_before_admission() {
    struct ClockOnly;
    impl Platform for ClockOnly {
        fn clock(&self) -> Option<&dyn Clock> {
            Some(&sdf_platform_native::NATIVE)
        }
    }

    let base = |x| {
        let mut list = EditList::new(Node::sphere(0.65));
        list.push(
            EditOp::SmoothUnion { k: 0.1 },
            Node::translate(Vec3::new(x, 0.1, 0.55), Node::sphere(0.24)),
        );
        list
    };
    let scene = base(-0.2).to_node();
    let mut session = EditSession::from_edit_list(base(-0.2));
    let first = session.rebased(base(0.3)).freeze();
    session = session.rebased(base(-0.45));
    let target = session.freeze();
    let mut serial = stream_at(&scene, Vec3::ZERO, 3, 4.);
    let expected = apply_revision(&mut serial, &target, 256);

    let mut stream = stream_at_with_platform(&scene, Vec3::ZERO, 3, 4., &ClockOnly);
    stream.set_model_proof_budget(Some(std::time::Duration::ZERO));
    let free = stream.allocator_mut().available();
    assert!(stream.queue_revision(first));
    assert!(stream.maybe_recenter(Vec3::ZERO).is_none());
    assert_eq!(stream.discard_queued_edits(), 1);
    assert_eq!(stream.allocator_mut().available(), free);
    assert!(stream.queue_revision(target.clone()));
    let mut slices = 0;
    while stream.maybe_recenter(Vec3::ZERO).is_none() {
        slices += 1;
        assert!(slices < 5000);
        assert!(stream.pending_revision().is_none());
        assert_eq!(stream.queued_revisions(), 1);
        assert_eq!(stream.revision_number(), 0);
        assert_eq!(stream.allocator_mut().available(), free);
    }
    assert!(slices > 1);
    let work = drain(&mut stream, &target.scene, &target.list, &target.index, 256);
    assert_eq!(scheduled(&work), expected);
    assert!(stream.publish().unwrap().edited);
    assert_matches_fresh(&stream, &target.scene, 3, 4.);
}

#[test]
fn moving_a_generated_part_rebakes_nearby_samples_and_keeps_brush_history() {
    let base = |x| {
        let mut list = EditList::new(Node::sphere(0.2));
        list.push(
            EditOp::Union,
            Node::translate(Vec3::new(x, 1.0, 1.0), Node::sphere(0.1)),
        );
        list
    };
    let mut stream = stream_at(&base(5.0).to_node(), Vec3::ZERO, 1, 64.0);
    let domain = stream.clipmap().level(0).unwrap().domain().unwrap();
    let cell = domain.index(32, 32, 32);
    let mut session = EditSession::from_edit_list(base(5.0));
    let handle = session.add(
        EditOp::Union,
        Node::translate(-Vec3::splat(3.0), Node::sphere(0.7)),
    );
    let initial = session.freeze();
    apply_revision(&mut stream, &initial, 256);
    let original = cpu_bake(&initial.list, &domain, cell).unwrap();
    for x in [1.9, 5.0] {
        session = session.rebased(base(x));
        let revision = session.freeze();
        assert_eq!(revision.authored, [handle]);
        assert_eq!(revision.scope, RevisionScope::Local);
        assert_eq!(revision.changes[0].kind, ChangeKind::Base);
        assert_eq!(
            cpu_bake(&revision.list, &domain, cell).unwrap() == original,
            x == 5.0
        );
        assert!(apply_revision(&mut stream, &revision, 256).contains(&(0, cell)));
        assert_matches_fresh(&stream, &revision.scene, 1, 64.0);
    }
    assert!(session.undo());
    let undone = session.freeze();
    assert!(undone.authored.is_empty());
    apply_revision(&mut stream, &undone, 256);
    assert_matches_fresh(&stream, &undone.scene, 1, 64.0);
}

#[test]
fn moves_clear_the_old_region_and_undo_restores_it() {
    let base = Node::sphere(1.0);
    let mut stream = stream_at(&base, Vec3::ZERO, 2, 8.0);
    let focus = stream.clipmap().focus();
    let base_occupancy = fresh_occupancy(&base, focus, 2, 8.0);

    let mut session = EditSession::new(base.clone()).expect("session");
    let handle = session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 0.0, 0.0), Node::sphere(0.5)),
    );
    let first = session.freeze();
    let scheduled_cells = apply_revision(&mut stream, &first, 512);
    assert!(!scheduled_cells.is_empty());
    assert_matches_fresh(&stream, &first.scene, 2, 8.0);

    // A cell that only the added sphere reaches.
    let old_cell = (0..stream.published_cells(0).unwrap().len())
        .find(|cell| {
            stream.published_cells(0).unwrap()[*cell] != EMPTY_SLOT && !base_occupancy[0][*cell]
        })
        .expect("the add must reach cells the base does not") as u32;
    let before_move = stream.published_cells(0).unwrap()[old_cell as usize];
    assert_ne!(before_move, EMPTY_SLOT);

    // Move the added sphere away; the old region must become empty.
    session.replace(
        handle,
        EditOp::Union,
        Node::translate(Vec3::new(-2.0, 0.0, 0.0), Node::sphere(0.5)),
    );
    let moved = session.freeze();
    apply_revision(&mut stream, &moved, 512);
    assert_eq!(
        stream.published_cells(0).unwrap()[old_cell as usize],
        EMPTY_SLOT,
        "the vacated region still points at a brick"
    );
    assert_matches_fresh(&stream, &moved.scene, 2, 8.0);

    // Undo the move: the original sphere returns, so its cell is occupied again.
    assert!(session.undo());
    let undone = session.freeze();
    apply_revision(&mut stream, &undone, 512);
    assert_ne!(
        stream.published_cells(0).unwrap()[old_cell as usize],
        EMPTY_SLOT,
        "undo did not restore the removed region"
    );
    assert_matches_fresh(&stream, &undone.scene, 2, 8.0);
}

#[test]
fn a_cut_into_a_solid_creates_a_surface_and_undo_removes_it() {
    let base = Node::sphere(1.5);
    let mut stream = stream_at(&base, Vec3::ZERO, 1, 8.0);
    let focus = stream.clipmap().focus();
    let base_occupancy = fresh_occupancy(&base, focus, 1, 8.0);

    let mut session = EditSession::new(base.clone()).expect("session");
    let handle = session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(1.35, 0.0, 0.0), Node::sphere(0.3)),
    );
    let cut = session.freeze();
    apply_revision(&mut stream, &cut, 512);
    assert_matches_fresh(&stream, &cut.scene, 1, 8.0);
    // The cut carves a pocket whose walls are surfaces the base did not have.
    let cells = stream.published_cells(0).unwrap();
    let cell = (0..cells.len())
        .find(|cell| cells[*cell] != EMPTY_SLOT && !base_occupancy[0][*cell])
        .expect("the cut must create a new surface") as u32;
    assert_ne!(
        stream.published_cells(0).unwrap()[cell as usize],
        EMPTY_SLOT,
        "the cut did not create the expected surface"
    );

    assert!(session.remove(handle));
    let undone = session.freeze();
    apply_revision(&mut stream, &undone, 512);
    assert_eq!(
        stream.published_cells(0).unwrap()[cell as usize],
        EMPTY_SLOT,
        "the cut's surface survived the undo"
    );
    assert_matches_fresh(&stream, &undone.scene, 1, 8.0);
}

#[test]
fn publication_waits_for_acknowledgement_and_abort_keeps_the_old_view() {
    let scene = Node::sphere(1.0);
    let mut stream = stream_at(&scene, Vec3::ZERO, 1, 8.0);
    let before: Vec<u32> = stream.published_cells(0).unwrap().to_vec();

    let mut session = EditSession::new(scene.clone()).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(1.2, 0.0, 0.0), Node::sphere(0.4)),
    );
    let revision = session.freeze();
    stream.queue_revision(revision.clone());
    let focus = stream.clipmap().focus();
    stream.maybe_recenter(focus).expect("transaction");
    let jobs = stream
        .plan_pending(
            &revision.scene,
            &revision.list,
            &revision.index,
            view(),
            512,
        )
        .expect("plan");
    assert!(!jobs.is_empty());
    assert!(!stream.ready_to_publish());
    assert!(stream.publish().is_err(), "publish must wait for the bake");

    // Aborting before acknowledgement retires the unpublished slots and keeps
    // the published grid exactly as it was.
    let reclaimed = stream.abort_pending("test abort");
    assert!(reclaimed > 0);
    assert_eq!(stream.published_cells(0).unwrap(), before.as_slice());
    stream.validate_published().expect("old view is intact");
    assert!(stream.failed_reason().is_some());
    assert!(stream.retry_failed_edit());

    let retry = stream.published_revision().cloned().expect("revision");
    let _ = retry;
    let focus = stream.clipmap().focus();
    stream.maybe_recenter(focus).expect("retry transaction");
    drain(
        &mut stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        512,
    );
    assert!(stream.ready_to_publish());
    stream.publish().expect("retry publish");
    assert_matches_fresh(&stream, &revision.scene, 1, 8.0);
}

#[test]
fn an_undersized_atlas_refuses_the_edit_and_keeps_rendering() {
    let scene = Node::sphere(1.0);
    let clipmap = Clipmap::around(config(1, 8.0), Vec3::ZERO).expect("clipmap");
    let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512)).expect("plan");
    // Room for the initial stack only: a copy-on-write edit cannot fit.
    let mut stream = ClipmapStream::from_plan(&plan, plan.total_slots + 4).expect("stream");
    stream.set_edit_headroom(1);
    stream.set_revision(initial_revision(&scene));
    stream.seed_bounds().expect("seed bounds");
    let before: Vec<u32> = stream.published_cells(0).unwrap().to_vec();

    let mut session = EditSession::new(scene).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(0.6, 0.0, 0.0), Node::sphere(0.9)),
    );
    let revision = session.freeze();
    stream.queue_revision(revision.clone());
    let focus = stream.clipmap().focus();
    assert!(
        stream.maybe_recenter(focus).is_none(),
        "the edit should be refused before staging"
    );
    assert!(stream.failed_reason().is_some());
    assert_eq!(stream.published_cells(0).unwrap(), before.as_slice());
    assert_eq!(stream.revision_number(), 0);
    stream.validate_published().expect("published view intact");
    assert_eq!(stream.pending_bricks(), 0);
}

#[test]
fn an_ordered_add_cut_add_batch_matches_a_fresh_plan_and_undos_one_stamp() {
    let base = Node::intersection([Node::sphere(12.0), Node::plane(Vec3::Y, 0.0)]);
    let mut stream = stream_at(&base, Vec3::ZERO, 2, 16.0);
    let resident = stream.resident_total();
    let mut session = EditSession::new(base).expect("session");
    let centre = Vec3::new(1.0, 0.75, 1.0);
    session.add(EditOp::Union, Node::translate(centre, Node::sphere(1.0)));
    session.add(EditOp::Subtract, Node::translate(centre, Node::sphere(0.6)));
    session.add(EditOp::Union, Node::translate(centre, Node::sphere(0.2)));

    let added = session.freeze();
    assert_eq!(added.scope, RevisionScope::Batch);
    assert!(added.list.eval(centre) < 0.0, "the last add fills the cut");
    let dirty = apply_revision(&mut stream, &added, 512);
    assert!(!dirty.is_empty() && dirty.len() < resident);
    assert_matches_fresh(&stream, &added.scene, 2, 16.0);

    assert!(session.undo());
    let undone = session.freeze();
    assert_eq!(undone.scope, RevisionScope::Local);
    assert_eq!(undone.authored.len(), 2);
    assert!(undone.list.eval(centre) > 0.0, "undo restores the cut");
    apply_revision(&mut stream, &undone, 512);
    assert_matches_fresh(&stream, &undone.scene, 2, 16.0);
}

#[test]
fn smooth_stamps_batch_in_order_and_undo_locally() {
    let base = Node::intersection([Node::sphere(12.0), Node::plane(Vec3::Y, 0.0)]);
    let mut stream = stream_at(&base, Vec3::ZERO, 2, 16.0);
    let resident = stream.resident_total();
    let mut session = EditSession::new(base).expect("session");
    let centre = Vec3::new(1.0, 0.75, 1.0);
    session.add(
        EditOp::SmoothUnion { k: 0.4 },
        Node::translate(centre, Node::sphere(1.0)),
    );
    session.add(EditOp::Union, Node::translate(centre, Node::sphere(0.8)));
    session.add(
        EditOp::SmoothSubtract { k: 0.25 },
        Node::translate(centre, Node::sphere(0.6)),
    );

    let added = session.freeze();
    assert_eq!(added.scope, RevisionScope::Batch);
    assert!(
        added.list.eval(centre) > 0.0,
        "the last stamp cuts the union"
    );
    let dirty = apply_revision(&mut stream, &added, 512);
    assert!(!dirty.is_empty() && dirty.len() < resident);
    assert_matches_fresh(&stream, &added.scene, 2, 16.0);

    assert!(session.undo());
    let undone = session.freeze();
    assert_eq!(undone.scope, RevisionScope::Local);
    assert_eq!(undone.authored.len(), 2);
    assert!(undone.list.eval(centre) < 0.0, "undo restores the union");
    apply_revision(&mut stream, &undone, 512);
    assert_matches_fresh(&stream, &undone.scene, 2, 16.0);
}

#[test]
fn a_batch_of_trailing_union_movers_stays_local_and_matches_a_fresh_plan() {
    let scene = Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ]);
    let mut stream = stream_at(&scene, Vec3::ZERO, 2, 16.0);
    let resident = stream.resident_total();
    assert!(resident > 0);

    let mut session = EditSession::new(scene.clone()).expect("session");
    let mut handles = Vec::new();
    for step in 0..4 {
        let angle = step as f64 / 4.0 * std::f64::consts::TAU;
        handles.push(session.add(
            EditOp::Union,
            Node::translate(
                Vec3::new(angle.cos() * 2.0, 0.6, angle.sin() * 2.0),
                Node::sphere(0.4),
            ),
        ));
    }
    let added = session.freeze();
    assert_eq!(
        added.scope,
        RevisionScope::Batch,
        "four trailing hard unions are one provable batch"
    );
    apply_revision(&mut stream, &added, 512);

    for (step, handle) in handles.iter().enumerate() {
        let angle = step as f64 / 4.0 * std::f64::consts::TAU + 0.15;
        session.replace(
            *handle,
            EditOp::Union,
            Node::translate(
                Vec3::new(angle.cos() * 2.2, 0.6, angle.sin() * 2.2),
                Node::sphere(0.4),
            ),
        );
    }
    let moved = session.freeze();
    assert_eq!(moved.scope, RevisionScope::Batch);
    let cells = apply_revision(&mut stream, &moved, 512);
    assert!(!cells.is_empty(), "the batch dirtied no brick");
    assert!(
        cells.len() < resident,
        "a four-handle batch scheduled {} of {resident} resident bricks; it fell back to the \
         whole stack",
        cells.len()
    );
    assert_matches_fresh(&stream, &moved.scene, 2, 16.0);
}

#[test]
fn a_trailing_capsule_move_restores_the_old_probe_and_matches_a_fresh_plan() {
    // Flat ground whose top face is y = 0. The capsule crosses it at an angle,
    // so its influence AABB is much larger than its own volume: exactly the
    // case the per-brick interval proof and direct scheduling target.
    let base = Node::translate(
        Vec3::new(0.0, -5.0, 0.0),
        Node::cuboid(Vec3::new(20.0, 5.0, 20.0)),
    );
    let mut stream = stream_at(&base, Vec3::ZERO, 2, 16.0);
    let mut session = EditSession::new(base.clone()).expect("session");

    let pose_a = CapsuleSample {
        a: Vec3::new(0.0, 1.0, 0.0),
        b: Vec3::new(0.0, -0.871, 0.0),
        radius: 0.6,
    };
    let pose_b = CapsuleSample {
        a: Vec3::new(3.0, 1.0, 0.0),
        b: Vec3::new(3.0, -0.871, 0.0),
        radius: 0.6,
    };
    let probe_a = pose_a.b;
    let probe_b = pose_b.b;

    let handle = session.add(EditOp::Subtract, pose_a.node());
    let a = session.freeze();
    assert_eq!(a.scope, RevisionScope::Local);
    apply_revision(&mut stream, &a, 512);
    assert_matches_fresh(&stream, &a.scene, 2, 16.0);
    assert!((a.scene.eval(probe_a) - 0.6).abs() < 1e-9);
    assert!((a.scene.eval(probe_b) + 0.871).abs() < 1e-9);

    // Move to B: the old cavity is restored and the new one opens.
    session.replace(handle, EditOp::Subtract, pose_b.node());
    let b = session.freeze();
    assert_eq!(b.scope, RevisionScope::Local);
    apply_revision(&mut stream, &b, 512);
    assert_matches_fresh(&stream, &b.scene, 2, 16.0);
    assert!((b.scene.eval(probe_a) + 0.871).abs() < 1e-9);
    assert!((b.scene.eval(probe_b) - 0.6).abs() < 1e-9);

    // Reverse: A is cut again and B is restored.
    session.replace(handle, EditOp::Subtract, pose_a.node());
    let reversed = session.freeze();
    apply_revision(&mut stream, &reversed, 512);
    assert_matches_fresh(&stream, &reversed.scene, 2, 16.0);
    assert!((reversed.scene.eval(probe_a) - 0.6).abs() < 1e-9);
    assert!((reversed.scene.eval(probe_b) + 0.871).abs() < 1e-9);

    // Remove: both probes are inside the original solid again.
    assert!(session.remove(handle));
    let removed = session.freeze();
    apply_revision(&mut stream, &removed, 512);
    assert_matches_fresh(&stream, &removed.scene, 2, 16.0);
    assert!((removed.scene.eval(probe_a) + 0.871).abs() < 1e-9);
    assert!((removed.scene.eval(probe_b) + 0.871).abs() < 1e-9);
}

#[test]
fn a_surface_hidden_inside_the_old_capsule_is_restored_when_it_moves_away() {
    // A slanted ground: the brick grid does not align with the surface, so some
    // bricks are wholly inside the moving capsule and also contain the base
    // surface. Cutting those bricks makes them uniformly positive and they keep
    // no stored surface; moving or removing the capsule must expose the hidden
    // base surface again. A "wholly inside the old node, therefore uniform"
    // shortcut misses exactly this case.
    let base = Node::intersection([
        Node::sphere(30.0),
        Node::plane(Vec3::new(0.2, 1.0, 0.1).normalize(), 0.0),
    ]);
    let mut stream = stream_at(&base, Vec3::ZERO, 2, 16.0);
    let mut session = EditSession::new(base.clone()).expect("session");
    let pose_a = CapsuleSample {
        a: Vec3::new(0.31, 1.0, 0.17),
        b: Vec3::new(0.31, -1.0, 0.17),
        radius: 0.6,
    };
    let pose_b = CapsuleSample {
        a: Vec3::new(2.31, 1.0, 0.17),
        b: Vec3::new(2.31, -1.0, 0.17),
        radius: 0.6,
    };

    let handle = session.add(EditOp::Subtract, pose_a.node());
    let a = session.freeze();
    assert_eq!(a.scope, RevisionScope::Local);
    apply_revision(&mut stream, &a, 512);
    assert_matches_fresh(&stream, &a.scene, 2, 16.0);

    session.replace(handle, EditOp::Subtract, pose_b.node());
    let b = session.freeze();
    apply_revision(&mut stream, &b, 512);
    assert_matches_fresh(&stream, &b.scene, 2, 16.0);

    assert!(session.remove(handle));
    let removed = session.freeze();
    apply_revision(&mut stream, &removed, 512);
    assert_matches_fresh(&stream, &removed.scene, 2, 16.0);
}

#[test]
fn a_steep_base_surface_outside_two_bricks_of_the_edit_is_still_rebaked() {
    // A steep field (gradient 10) makes a subtract change retained bricks far
    // outside its world AABB: the reach is bounded by the published brick's
    // minimum field, not by a fixed number of bricks. An unconditional AABB
    // cutoff of two bricks misses those bricks.
    let base = Node::scale(Vec3::splat(0.1), Node::sphere(100.0));
    let mut stream = stream_at(&base, Vec3::new(10.0, 0.0, 0.0), 2, 16.0);
    let mut session = EditSession::new(base.clone()).expect("session");
    // Radius 1 at x = 13: the base surface at x = 10 is two metres from the
    // edit's world AABB, but the base field is about -4 inside a surface brick.
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(13.0, 0.0, 0.0), Node::sphere(1.0)),
    );
    let revision = session.freeze();
    assert_eq!(revision.scope, RevisionScope::Local);
    let level = stream.clipmap().level(0).expect("level 0");
    let domain = level.domain().expect("domain");
    let cell_at = |x| {
        let (x, y, z) = level
            .brick_coords(Vec3::new(x, 0.0, 0.0))
            .expect("base surface cell");
        domain.index(x, y, z)
    };
    let inside = cell_at(9.99);
    let outside = cell_at(10.0);
    let base_list = EditList::from_node(&base).expect("base list");
    assert_ne!(
        cpu_bake(&base_list, &domain, inside),
        cpu_bake(&revision.list, &domain, inside),
        "the inside brick's stored field changes"
    );
    assert_eq!(
        cpu_bake(&base_list, &domain, outside),
        cpu_bake(&revision.list, &domain, outside),
        "the outside brick's stored field is unchanged"
    );

    let outside_slot = stream.published_cells(0).unwrap()[outside as usize];
    assert_ne!(
        outside_slot, EMPTY_SLOT,
        "fixture must have a retained brick"
    );
    let scheduled = apply_revision(&mut stream, &revision, 512);
    assert_matches_fresh(&stream, &revision.scene, 2, 16.0);
    // The tighter interval keeps the unchanged half of the boundary while
    // still detecting the change two metres beyond the cutter's AABB.
    assert!(
        scheduled.contains(&(0, inside)),
        "the retained base surface cell {inside} was not rebaked"
    );
    assert_eq!(
        stream.published_cells(0).unwrap()[outside as usize],
        outside_slot,
        "the unchanged outside brick should keep its slot"
    );
}

#[test]
fn an_offset_scaled_union_reaches_empty_blocks_outside_its_edit_box() {
    let base_extent = 16.0;
    let base = Node::translate(Vec3::new(-6.0, 0.0, 0.0), Node::sphere(0.5));
    let mut stream = stream_at(&base, Vec3::ZERO, 1, base_extent);
    let mut session = EditSession::new(base.clone()).expect("session");
    // The transform divides coordinates by 20 without rescaling distances.
    // The 0.2 field offset expands the sphere by 4 m, not 0.2 m.
    let edit = Node::offset(Node::scale(Vec3::splat(20.0), Node::sphere(0.05)), 0.2);
    let point = Vec3::new(4.9, 0.1, 0.1);
    assert!(!edit.aabb().contains(point));
    assert!(edit.eval(point) < 0.0);
    let handle = session.add(EditOp::Union, edit);
    let added = session.freeze();
    assert_eq!(added.scope, RevisionScope::Local);
    apply_revision(&mut stream, &added, 512);
    assert_matches_fresh(&stream, &added.scene, 1, base_extent);

    assert!(session.remove(handle));
    let removed = session.freeze();
    apply_revision(&mut stream, &removed, 512);
    assert_matches_fresh(&stream, &base, 1, base_extent);
}

#[test]
fn deformation_moves_the_surface_into_empty_cells_and_undo_restores_it() {
    let base = Node::sphere(0.8);
    let mut stream = stream_at(&base, Vec3::ZERO, 1, 4.0);
    let mut session = EditSession::new(base.clone()).unwrap();
    let initial = session.deformation();
    let delta = Vec3::Z * 0.15;
    let target = Vec3::Z * 0.95;
    let warp = sdf_core::Warp::grab(target, 0.60, delta).unwrap();
    session.set_deformation(initial.appended(warp));
    let revision = session.freeze();
    let jobs = apply_revision(&mut stream, &revision, 64);
    assert!(!jobs.is_empty());
    assert!(
        jobs.len() < 5000,
        "a local warp should not rebake the whole sphere"
    );
    let domain = stream.clipmap().level(0).unwrap().domain().unwrap();
    assert!(
        jobs.iter()
            .any(|&(level, cell)| level == 0 && domain.brick_aabb(cell).contains(target))
    );
    assert_matches_fresh(&stream, &revision.scene, 1, 4.0);
    session.set_deformation(initial);
    let undo = session.freeze();
    apply_revision(&mut stream, &undo, 64);
    assert_matches_fresh(&stream, &base, 1, 4.0);
}

#[test]
fn sample_bounds_are_generation_gated_and_cleared_by_abort() {
    let scene = Node::sphere(4.0);
    let mut stream = stream_at(&scene, Vec3::ZERO, 2, 16.0);
    assert_eq!(stream.sample_bounds_count(), 0);

    let mut session = EditSession::new(scene.clone()).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(4.0, 0.0, 0.0), Node::sphere(0.5)),
    );
    let revision = session.freeze();
    assert!(stream.queue_revision(revision.clone()));
    let focus = stream.clipmap().focus();
    stream.maybe_recenter(focus).expect("edit transaction");
    let jobs = drain(
        &mut stream,
        &revision.scene,
        &revision.list,
        &revision.index,
        256,
    );
    assert!(!jobs.is_empty(), "the edit scheduled no bricks");
    let slot = jobs[0].slot;
    let generation = stream.slot_generation(slot).expect("slot token");
    assert!(
        generation > 0,
        "a new allocation must advance the generation"
    );
    assert_eq!(
        stream.apply_sample_bounds(&[(slot, generation - 1, 0.1, 0.2)]),
        0,
        "a stale generation must not install bounds"
    );
    assert_eq!(stream.slot_sample_bounds(slot), None);
    assert_eq!(
        stream.apply_sample_bounds(&[(slot, generation, 0.1, 0.2)]),
        1
    );
    let (lo, hi) = stream.slot_sample_bounds(slot).expect("installed bounds");
    assert!((lo - (0.1 - 1e-4)).abs() < 1e-6);
    assert!((hi - (0.2 + 1e-4)).abs() < 1e-6);

    let reclaimed = stream.abort_pending("sample bounds test");
    assert!(reclaimed > 0);
    assert_eq!(stream.slot_sample_bounds(slot), None);
    assert!(stream.slot_generation(slot).unwrap() > generation);
    assert_eq!(
        stream.apply_sample_bounds(&[(slot, generation, 0.1, 0.2)]),
        0
    );
}

#[test]
fn deformed_addition_planning_matches_with_an_external_worker() {
    let base = Node::sphere(4.0);
    let mut session = EditSession::new(base.clone()).expect("session");
    let warp = sdf_core::Warp::grab(Vec3::new(0.0, 0.0, 4.0), 1.5, Vec3::new(0.0, 0.0, 0.15))
        .expect("grab warp");
    let mut state = session.deformation();
    for _ in 0..10 {
        state = state.appended(warp);
    }
    state = state.preview(warp);
    assert!(session.set_deformation(state));
    let before = session.freeze();
    let hit = before
        .scene
        .trace_deformed(&sdf_core::Ray::new(
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::new(0.0, 0.0, -1.0),
        ))
        .expect("probe ray hit")
        .1;
    session.add(
        EditOp::SmoothUnion { k: 0.05 },
        Node::translate(hit, Node::sphere(0.2)),
    );
    let target = session.freeze();
    assert!(
        target.list.has_deformation(),
        "fixture must carry deformation fields"
    );

    type Schedule = Vec<(u32, u32, Vec<u32>)>;
    let schedule = |external: bool| -> Schedule {
        let mut stream = stream_at(&base, Vec3::ZERO, 2, 16.0);
        apply_revision(&mut stream, &before, 512);
        assert!(stream.queue_revision(target.clone()));
        let focus = stream.clipmap().focus();
        stream.maybe_recenter(focus).expect("edit transaction");
        if external {
            stream.set_external_edit_planning(true);
            let request = stream.take_edit_plan_request().expect("worker request");
            assert!(stream.waiting_for_edit_plan());
            let mut worker = sdf_core::clipmap_stream::edit_planning::EditPlanner::default();
            let bricks = worker.plan(request).expect("worker plan");
            assert!(stream.complete_edit_plan(target.number, bricks));
            assert!(!stream.waiting_for_edit_plan());
            stream.set_external_edit_planning(false);
        }
        let mut jobs = Vec::new();
        for _ in 0..100_000 {
            if stream.ready_to_publish() {
                break;
            }
            let batch = stream
                .plan_pending_with_budget(
                    &target.scene,
                    &target.list,
                    &target.index,
                    view(),
                    PlanBudget::EditWork {
                        cells: 8192,
                        deadline: None,
                    },
                    None,
                )
                .expect("plan pending");
            stream.acknowledge(&batch).expect("acknowledge");
            jobs.extend(batch);
        }
        assert!(stream.ready_to_publish(), "deformed edit never drained");
        stream.publish().expect("publish");
        let mut scheduled: Schedule = jobs
            .into_iter()
            .map(|job| (job.level, job.cell, job.active))
            .collect();
        scheduled.sort_unstable();
        scheduled
    };

    let serial = schedule(false);
    let external = schedule(true);
    assert!(!serial.is_empty(), "the deformation edit dirtied nothing");
    assert_eq!(
        external, serial,
        "the field-carrying external worker changed the schedule"
    );
}

#[test]
fn deformation_batches_publish_coarse_first_when_enabled() {
    check_deformation_refill(false);
}

#[test]
fn geometric_refinement_never_defers_the_grab_footprint() {
    check_deformation_refill(true);
}

fn check_deformation_refill(adaptive: bool) {
    let base = Node::sphere(2.0);
    let clipmap_config = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        base_extent: 4.0,
        levels: 3,
        grid: BRICK_GRID,
        focus_bias: 0.0,
    };
    let clipmap = Clipmap::around(clipmap_config, Vec3::ZERO).expect("clipmap");
    let capacity = atlas_capacity(512);
    let plan = ClipmapPlan::plan(&base, clipmap, capacity).expect("plan");
    let mut stream = ClipmapStream::from_plan(&plan, capacity).expect("stream");
    stream.set_revision(initial_revision(&base));
    stream.seed_bounds().expect("seed bounds");

    let mut session = EditSession::new(base.clone()).expect("session");
    let base_state = session.deformation();
    let warp1 =
        Warp::grab(Vec3::new(0.0, 0.0, 1.0), 0.8, Vec3::new(0.2, 0.0, 0.0)).expect("first warp");
    let warp2 =
        Warp::grab(Vec3::new(0.5, 0.0, 1.0), 0.8, Vec3::new(-0.2, 0.0, 0.0)).expect("second warp");

    assert!(session.set_deformation(base_state.preview(warp1)));
    let first = session.freeze();
    assert!(stream.queue_revision(first.clone()));
    let focus = stream.clipmap().focus();
    stream
        .maybe_recenter(focus)
        .expect("first field transaction");
    let _ = drain(&mut stream, &first.scene, &first.list, &first.index, 4096);
    assert!(stream.ready_to_publish());
    stream.publish().expect("publish first field");
    assert!(!stream.deformation_refill_pending());

    assert!(session.set_deformation(base_state.preview(warp2)));
    let target = session.freeze();
    assert_eq!(target.scope, RevisionScope::Batch);
    assert!(
        target
            .changes
            .iter()
            .all(|change| change.kind == ChangeKind::Deform)
    );
    stream.set_progressive_deformation_min_cells(Some(1));
    assert!(stream.queue_revision(target.clone()));
    let focus = stream.clipmap().focus();
    stream
        .maybe_recenter(focus)
        .expect("deformation preview batch");
    let jobs = drain(
        &mut stream,
        &target.scene,
        &target.list,
        &target.index,
        4096,
    );
    assert!(stream.ready_to_publish());
    let published = stream.publish().expect("publish progressive deformation");
    assert!(published.edited);
    assert!(!jobs.is_empty(), "the deformation batch scheduled nothing");
    assert!(
        jobs.iter().all(|job| job.level > 0),
        "the finest level should be deferred, scheduled {:?}",
        jobs.iter()
            .map(|job| (job.level, job.cell))
            .collect::<Vec<_>>()
    );
    assert!(
        stream
            .published_cells(0)
            .unwrap()
            .contains(&UNRESOLVED_SLOT)
    );
    assert!(stream.stats().progressive_edits >= 1);
    assert!(stream.stats().deferred_edit_cells > 0);
    assert!(stream.has_unresolved_regions());
    assert!(stream.has_deferred_camera_work(Vec3::ZERO));
    stream.validate_published().unwrap();

    assert!(stream.deformation_refill_pending());
    stream.set_hold_fine_regions(true);
    assert!(!stream.deformation_refill_pending());
    for _ in 0..8 {
        let _ = stream.update_camera(view(), Vec3::ZERO);
        let _ = drain(
            &mut stream,
            &target.scene,
            &target.list,
            &target.index,
            4096,
        );
        if stream.ready_to_publish() {
            let publication = stream.publish().unwrap();
            assert!(!publication.edited, "refill must keep the edit revision");
        }
    }
    assert!(stream.holds_fine_regions());
    assert!(
        stream
            .published_cells(0)
            .unwrap()
            .contains(&UNRESOLVED_SLOT),
        "fine regions refilled while held"
    );
    assert!(stream.has_unresolved_regions());
    if adaptive {
        // Even a perfectly linear parent must allow this revision's fine
        // footprint to finish before handing off the captured preview.
        assert!(stream.enable_geometric_refinement(720, 0.15));
        for (slot, generation) in stream.published_slot_tokens() {
            stream.apply_geometric_error(slot, generation, 0.0);
        }
    }
    stream.set_hold_fine_regions(false);
    assert!(stream.deformation_refill_pending());

    for _ in 0..512 {
        if !stream
            .published_cells(0)
            .unwrap()
            .contains(&UNRESOLVED_SLOT)
        {
            break;
        }
        // This stationary scene only has holes from the deformation batch.
        // Partial regional publications must not retire its preview early.
        assert!(stream.deformation_refill_pending());
        let _ = stream.update_camera(view(), Vec3::ZERO);
        let _ = drain(
            &mut stream,
            &target.scene,
            &target.list,
            &target.index,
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
    assert!(!stream.has_unresolved_regions());
    assert!(!stream.deformation_refill_pending());

    let reference = ClipmapPlan::plan(&target.scene, stream.clipmap().clone(), capacity)
        .expect("reference plan");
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
fn held_previews_skip_fine_boxes_even_when_no_new_cells_are_deferred() {
    check_repeated_warp_work(true);
}

#[test]
fn released_warps_do_not_synchronously_plan_the_previous_refill() {
    check_repeated_warp_work(false);
}

fn check_repeated_warp_work(held: bool) {
    let base = Node::sphere(1.0);
    let clipmap = Clipmap::around(
        ClipmapConfig {
            coverage: Coverage::RingRegions(1),
            ..config(3, 4.0)
        },
        Vec3::ZERO,
    )
    .unwrap();
    let capacity = atlas_capacity(512);
    let plan = ClipmapPlan::plan(&base, clipmap, capacity).unwrap();
    let mut stream = ClipmapStream::from_plan(&plan, capacity).unwrap();
    stream.set_revision(initial_revision(&base));
    stream.seed_bounds().unwrap();
    stream.set_hold_fine_regions(held);
    stream.set_progressive_deformation_min_cells(Some(64));
    let mut session = EditSession::new(base).unwrap();
    let before = session.deformation();
    let mut first_work = None;
    for strength in [0.2, 0.4, 0.6] {
        let warp = Warp::pinch(Vec3::Z, 0.6, Vec3::Z, strength).unwrap();
        assert!(session.set_deformation(before.preview(warp)));
        let target = session.freeze();
        assert!(stream.queue_revision(target.clone()));
        let stats = stream.maybe_recenter(Vec3::ZERO).unwrap();
        let work = stream.pending_bricks();
        if let Some(first) = first_work {
            assert_eq!(
                stats.deferred_edit_cells, 0,
                "fine cells already unresolved"
            );
            assert_eq!(work, first, "repeated preview planned held cells");
        } else {
            assert!(stats.deferred_edit_cells > 0);
            assert!(work > 0);
            first_work = Some(work);
        }
        let jobs = drain(
            &mut stream,
            &target.scene,
            &target.list,
            &target.index,
            4096,
        );
        assert!(jobs.iter().all(|job| job.level > 0));
        stream.publish().unwrap();
        stream.validate_published().unwrap();
        // Leave exactly enough room to admit the same coarse work next
        // time. Already unresolved fine cells must not reserve atlas slots.
        let available = stream.allocator_mut().available();
        stream.set_edit_headroom(available - work);
    }
}
