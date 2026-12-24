//! Phase 8 GPU revisions: live add/cut/undo, fine-patch atomicity, stale-corpus
//! repacking, and the bake-value oracle on dirty bricks.

use sdf_core::animation_workload::AnimationScenario;
use sdf_core::brickmap::{BRICK_GRID, EMPTY_SLOT};
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::clipmap_stream::UNRESOLVED_SLOT;
use sdf_core::detail::{DetailPatchState, DetailPlan};
use sdf_core::revision::{EditSession, RevisionRef, RevisionScope};
use sdf_core::{
    Aabb, Camera, EditIndex, EditList, EditOp, Node, Ray, RenderSettings, Vec3, compile,
};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, GpuFrame, StreamStep};

fn context() -> GpuContext {
    GpuContext::new().expect("GPU context")
}

fn scene() -> Node {
    Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ])
}

fn config(levels: u32, base_extent: f64) -> ClipmapConfig {
    ClipmapConfig {
        base_extent,
        levels,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    }
}

fn render_config(width: u32, height: u32, step_scale: f32) -> ClipmapRenderConfig {
    ClipmapRenderConfig {
        width,
        height,
        atlas_side: 512,
        step_scale,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    }
}

fn settings(width: u32, height: u32) -> RenderSettings {
    RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 60.0,
    }
}

fn camera(eye: Vec3, target: Vec3) -> Camera {
    Camera {
        eye,
        target,
        up: Vec3::Y,
        fov_y: 45.0_f64.to_radians(),
    }
}

fn step_scale(scene: &Node) -> f32 {
    1.0 / scene.lipschitz().max(1.0) as f32
}

fn plan_for(scene: &Node, focus: Vec3, levels: u32, base_extent: f64) -> ClipmapPlan {
    ClipmapPlan::plan(
        scene,
        Clipmap::around(config(levels, base_extent), focus).expect("clipmap"),
        atlas_capacity(512),
    )
    .expect("plan")
}

/// Drive `stream_step` until the queued revision publishes.
fn publish(
    renderer: &mut ClipmapRenderer,
    revision: &RevisionRef,
    eye: Vec3,
    target: Vec3,
    budget: usize,
) -> StreamStep {
    // A revision may already be queued by a caller that observed an earlier
    // step; queueing it again is harmless and returns false.
    let _ = renderer.queue_revision(revision.clone());
    let direction = (target - eye).normalize_or_zero();
    let mut idle = 0;
    for _ in 0..4000 {
        let step = renderer
            .stream_step(
                &revision.scene,
                eye,
                direction,
                45.0_f64.to_radians(),
                budget,
            )
            .expect("stream step");
        if let Some(failed) = &step.failed {
            panic!("edit {} failed: {failed}", revision.number);
        }
        let worked = step.started.is_some()
            || step.planned > 0
            || step.detail_baked > 0
            || step.pending > 0
            || step.queued_revisions > 0
            || step.published.is_some();
        if let Some(published) = &step.published {
            // A camera-only transaction can publish the previous revision while
            // the edit is still queued. That is progress, not this target.
            if published.revision == revision.number {
                assert_eq!(step.revision, revision.number, "wrong revision published");
                return step;
            }
        }
        if worked {
            idle = 0;
            if step.pending > 0 && step.baked == 0 && step.published.is_none() {
                // Headless polling has no redraw pacing while the CPU worker runs.
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        } else {
            idle += 1;
            assert!(idle < 4, "edit {} made no progress", revision.number);
        }
    }
    panic!("edit {} never published", revision.number);
}

#[allow(clippy::too_many_arguments)]
fn fresh_stream_scene(
    ctx: &GpuContext,
    scene: &Node,
    focus: Vec3,
    levels: u32,
    base_extent: f64,
    width: u32,
    height: u32,
    cam: &Camera,
) -> GpuFrame {
    let plan = plan_for(scene, focus, levels, base_extent);
    let list = EditList::from_node(scene).expect("list");
    let index = EditIndex::build(&list);
    let mut renderer = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &list,
        &index,
        plan,
        render_config(width, height, 1.0 / scene.lipschitz().max(1.0) as f32),
    )
    .expect("fresh renderer");
    renderer.build().expect("fresh bake");
    renderer
        .render(cam, &settings(width, height), DebugView::Shaded)
        .expect("fresh render");
    renderer.read_frame().expect("fresh frame")
}

fn compare_frames(actual: &GpuFrame, expected: &GpuFrame, min_iou: f64) {
    let mut shared = 0usize;
    let mut either = 0usize;
    for (a, b) in actual.gbuffer.hit.iter().zip(&expected.gbuffer.hit) {
        if *a != 0 || *b != 0 {
            either += 1;
        }
        if *a != 0 && *b != 0 {
            shared += 1;
        }
    }
    assert!(either > 0, "both renders missed everything");
    let iou = shared as f64 / either as f64;
    assert!(iou >= min_iou, "hit IoU {iou:.4} < {min_iou}");
    let mut compared = 0usize;
    let mut worst = 0.0f64;
    for ((a, b), (da, db)) in actual
        .gbuffer
        .hit
        .iter()
        .zip(&expected.gbuffer.hit)
        .zip(actual.gbuffer.depth.iter().zip(&expected.gbuffer.depth))
    {
        if *a != 0 && *b != 0 {
            worst = worst.max(f64::from((da - db).abs()));
            compared += 1;
        }
    }
    assert!(compared > 0);
    assert!(worst < 0.05, "depth difference {worst} m");
}

// Check the same R8 quantisation contract for clipmap and fine-patch bricks.
fn compare_brick_to_field(
    samples: &[u8],
    scale: f32,
    list: &EditList,
    sample_position: impl Fn(u32, u32, u32) -> Vec3,
) {
    let clamp = f64::from(scale) * 0.5;
    let step = f64::from(scale) / 255.0;
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let p = sample_position(x, y, z);
                let teacher = list.eval(p);
                let byte = samples[(x + 8 * (y + 8 * z)) as usize];
                let decoded = (f64::from(byte) / 255.0 - 0.5) * f64::from(scale);
                let tolerance = if teacher.abs() > clamp {
                    step + 1e-6
                } else {
                    0.5 * step + 1e-5
                };
                assert!(
                    (decoded - teacher.clamp(-clamp, clamp)).abs() <= tolerance,
                    "sample at {p:?}: GPU {decoded} vs CPU {teacher} (step {step}, clamp {clamp})"
                );
                if teacher.abs() > 2.0 * step {
                    assert_eq!(decoded.signum(), teacher.signum(), "sign flip at {p:?}");
                }
            }
        }
    }
}

fn ray_crosses_box(ray: Ray, bounds: Aabb) -> bool {
    let (mut enter, mut exit) = (0.0_f64, f64::INFINITY);
    for axis in 0..3 {
        if ray.dir[axis].abs() < 1e-12 {
            if !(bounds.min[axis]..=bounds.max[axis]).contains(&ray.origin[axis]) {
                return false;
            }
        } else {
            let a = (bounds.min[axis] - ray.origin[axis]) / ray.dir[axis];
            let b = (bounds.max[axis] - ray.origin[axis]) / ray.dir[axis];
            enter = enter.max(a.min(b));
            exit = exit.min(a.max(b));
        }
    }
    enter <= exit
}

#[test]
fn gpu_capsule_move_and_removal_match_fresh_on_published_lattice() {
    let ctx = context();
    let scenario = AnimationScenario::CapsuleFixed;
    let camera_sample = scenario.camera_path().sample_at(0.0, scenario.fov_y());
    // A wider ground view than the capsule's own camera: the influence boxes
    // then leave a genuine outside-footprint region. The cutter poses still come
    // from the scenario camera above.
    let cam = Camera::new(
        Vec3::new(0.0, 3.2, 17.0),
        Vec3::new(0.0, -0.4, 9.2),
        Vec3::Y,
        55.0_f64.to_radians(),
    );
    let cutter = scenario.cutter().expect("fixed cutter");
    let poses = [0.5, 1.5].map(|t| cutter.sample_at(&camera_sample, t));
    let walls = poses.map(|p| p.b + p.axis() * p.radius);

    // Keep the production sweep, but use a bounded flat ground control instead
    // of rebaking the full 2 km world three times in a focused test. Shrink L0
    // so the entrance is in L0 but the far wall is in L1. Pin detail at A only:
    // A exercises the authoritative patch map and B the uncovered ring seam.
    let base = Node::translate(
        Vec3::new(0.0, -1.25, 10.0),
        Node::cuboid(Vec3::new(3.0, 1.25, 2.5)),
    );
    let regions = [Aabb::new(
        Vec3::new(-2.05, -1.5, 8.55),
        Vec3::new(-0.5, 0.10, 10.55),
    )];
    // The stream window is centred on the cutter fixture, not the wider view.
    let lattice = Clipmap::around(config(2, 6.0), camera_sample.eye).expect("lattice");
    let level0 = lattice.level(0).unwrap();
    for pose in &poses {
        let entrance = camera_sample.eye - pose.axis() * (camera_sample.eye.y / pose.axis().y);
        assert!(level0.aabb().contains(entrance), "entrance must be in L0");
    }
    let fine_brick = level0.brick_size();
    let detail_layout = DetailPlan::plan(&base, &regions, fine_brick, usize::MAX).unwrap();
    let a_fine_cell = (walls[0] / fine_brick).floor();
    let mut map_offset = 0;
    let mut a_fine_entry = None;
    for patch in &detail_layout.patches {
        assert!(!patch.bounds(fine_brick).contains(walls[1]));
        let patch_state = DetailPatchState {
            origin_cell: (patch.origin / fine_brick).round().as_i64vec3().to_array(),
            dims: patch.dims,
            map_offset,
        };
        a_fine_entry = a_fine_entry.or(patch_state.entry(a_fine_cell.as_i64vec3().to_array()));
        map_offset += patch.cells.len();
    }
    let a_fine_entry = a_fine_entry.expect("A's wall must be inside a fine patch");
    let b_wall_level = lattice.level_for_point(walls[1]).unwrap();
    assert_eq!(
        b_wall_level.level(),
        1,
        "B's wall must be beyond the L0 seam"
    );
    let b_wall_cell = b_wall_level.brick_coords(walls[1]).unwrap();

    let (width, height) = (192, 144);
    let settings = settings(width, height);
    let gpu_config = render_config(width, height, step_scale(&base));
    let capacity = gpu_config.atlas_capacity();
    let mut session = EditSession::new(base.clone()).expect("session");
    let mut renderer = ClipmapRenderer::new_refined(
        ctx.device(),
        ctx.queue(),
        &base,
        ClipmapPlan::plan(&base, lattice.clone(), capacity).expect("base plan"),
        gpu_config,
        &regions,
        true,
    )
    .expect("refined streaming renderer");
    let capture = |r: &ClipmapRenderer| {
        r.render(&cam, &settings, DebugView::Shaded)
            .expect("render");
        r.read_frame().expect("read frame")
    };
    let before = capture(&renderer);
    let mut handle = None;
    for (label, active) in [("A", Some(0)), ("B", Some(1)), ("removed", None)] {
        match active {
            Some(0) => handle = Some(session.add(EditOp::Subtract, poses[0].node())),
            Some(1) => assert!(session.replace_transient(
                handle.unwrap(),
                EditOp::Subtract,
                poses[1].node(),
            )),
            None => assert!(session.remove(handle.unwrap())),
            _ => unreachable!(),
        }
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Local, "{label}");
        // Stream focus follows the fixture camera; the wider view camera only
        // renders. A recenter toward the view would invalidate the lattice.
        let published = publish(
            &mut renderer,
            &revision,
            camera_sample.eye,
            camera_sample.target,
            4096,
        );
        assert!(published.stream.rebaked > 0, "{label}: no level rebakes");
        assert_eq!(published.detail_remaining, 0, "{label}");
        renderer
            .validate_stream()
            .expect("published allocation state");

        // Build independently from the ordered edits at the exact streamed
        // lattice, not by re-snapping the render eye to a new set of grids.
        let published_lattice = renderer.stream().unwrap().clipmap();
        assert_eq!(published_lattice, &lattice, "{label}: lattice drift");
        let fresh = ClipmapRenderer::new_refined_list(
            ctx.device(),
            ctx.queue(),
            &revision.scene,
            &revision.list,
            ClipmapPlan::plan(&revision.scene, published_lattice.clone(), capacity).unwrap(),
            gpu_config,
            &regions,
            false,
        )
        .unwrap_or_else(|err| panic!("{label}: fresh build: {err}"));
        let expected = capture(&fresh);
        let streamed = capture(&renderer);
        eprintln!("comparing capsule publication {label} to its fresh build");
        compare_frames(&streamed, &expected, 0.999);

        // Non-vacuous atlas checks: A must allocate an empty-to-live fine
        // brick at the cap, while B must allocate an L1 brick at its cap. Both
        // interior bricks must disappear as soon as the cutter moves away.
        let fine_slot = renderer.detail_map().unwrap()[a_fine_entry];
        assert_eq!(
            fine_slot != EMPTY_SLOT,
            active == Some(0),
            "{label}: A fine cap"
        );
        if fine_slot != EMPTY_SLOT {
            let (bytes, scale) = renderer.read_brick(fine_slot).expect("A fine cap bytes");
            compare_brick_to_field(&bytes, scale, &revision.list, |x, y, z| {
                (a_fine_cell + Vec3::new(x as f64, y as f64, z as f64) / 7.0) * fine_brick
            });
        }
        let coarse_slot = renderer.slot_of(1, b_wall_cell);
        assert_eq!(
            coarse_slot.is_some(),
            active == Some(1),
            "{label}: B L1 cap"
        );
        if let Some(slot) = coarse_slot {
            let (bytes, scale) = renderer.read_brick(slot).expect("B L1 cap bytes");
            compare_brick_to_field(&bytes, scale, &revision.list, |x, y, z| {
                renderer.sample_position(1, b_wall_cell, (x, y, z)).unwrap()
            });
        }

        let mut cavity_pixels = [0; 2];
        let mut outside_pixels = 0;
        let mut outside_hit_changes = 0;
        let mut outside_worst_depth = 0.0_f32;
        let outside_boxes = poses.map(|p| p.influence().expand(2.0 * b_wall_level.brick_size()));
        for (i, &hit) in streamed.gbuffer.hit.iter().enumerate() {
            let (x, y) = (i % settings.width, i / settings.width);
            let ray = cam.ray(
                (x as f64 + 0.5) / f64::from(width),
                (y as f64 + 0.5) / f64::from(height),
                f64::from(width) / f64::from(height),
            );
            let depth = streamed.gbuffer.depth[i];
            let original = before.gbuffer.depth[i];
            let fresh_depth = expected.gbuffer.depth[i];
            for (j, _pose) in poses.iter().enumerate() {
                // The cut opens the ground toward the far cap, so a cavity
                // pixel is one whose depth grew by more than a metre. Its
                // streamed depth must equal the fresh build, not an analytic
                // entrance approximation that only holds for axis-aligned rays.
                if active == Some(j) && depth - original > 1.0 {
                    cavity_pixels[j] += 1;
                    assert_eq!(hit, 1, "{label}: missing cavity/ground at ({x}, {y})");
                    assert_eq!(
                        expected.gbuffer.hit[i], 1,
                        "{label}: fresh build missed ({x}, {y})"
                    );
                    assert!(
                        (depth - fresh_depth).abs() < 0.025,
                        "{label}: probe {j} pixel ({x}, {y}) has streamed {depth} vs fresh {fresh_depth}"
                    );
                }
            }
            // Before/after at the fixed camera, independent of the global IoU.
            // Allow two coarse bricks of padding for sampled influence at faces.
            if !outside_boxes
                .iter()
                .any(|&bounds| ray_crosses_box(ray, bounds))
            {
                outside_pixels += 1;
                let was_hit = before.gbuffer.hit[i];
                outside_hit_changes += usize::from(hit != was_hit);
                if hit != 0 && was_hit != 0 {
                    outside_worst_depth = outside_worst_depth.max((depth - original).abs());
                }
            }
        }
        eprintln!(
            "{label}: cavity pixels {cavity_pixels:?}; outside footprint: {outside_hit_changes}/{outside_pixels} hit changes, {outside_worst_depth:.6} m max depth delta"
        );
        for (j, n) in cavity_pixels.iter().enumerate() {
            if active == Some(j) {
                assert!(*n > 50, "{label}: empty probe {j}");
            }
        }
        assert!(
            outside_pixels > settings.width * settings.height / 4,
            "{label}: no outside-footprint pixels ({outside_pixels})"
        );
        assert_eq!(outside_hit_changes, 0, "{label}: changed outside footprint");
        assert!(
            outside_worst_depth < 0.005,
            "{label}: outside depth drift {outside_worst_depth} m"
        );
        if active.is_none() {
            // Removing the only edit must restore even pixels inside both
            // influence boxes, not just the cavity probes or the unaffected area.
            assert_eq!(
                streamed.gbuffer.hit, before.gbuffer.hit,
                "removal left holes"
            );
            let worst = streamed
                .gbuffer
                .depth
                .iter()
                .zip(&before.gbuffer.depth)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                worst < 0.005,
                "full-frame restoration depth drift {worst} m"
            );
        }
    }
}

#[test]
fn gpu_rebased_camera_keeps_a_cut_published_during_its_bakes() {
    let ctx = context();
    if std::env::var("SDF_GPU_CLASSIFY").as_deref() == Ok("on") {
        // The GPU classifier publishes a transaction in one submission; this
        // CPU-path test asserts CPU-chunk pacing while a cut is rebased against a camera move.
        return;
    }
    let base = Node::cuboid(Vec3::new(20.0, 1.1, 20.0));
    let mut session = EditSession::new(base.clone()).unwrap();
    let mut renderer = ClipmapRenderer::new_refined(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, Vec3::ZERO, 3, 8.0),
        render_config(96, 72, step_scale(&base)),
        &[],
        true,
    )
    .unwrap();
    renderer.set_interleave_camera_edits(true);
    renderer.set_edit_plan_chunk(4096);
    let cut = |x| Node::translate(Vec3::new(x, 1.0, 0.0), Node::sphere(0.4));
    let handle = session.add(EditOp::Subtract, cut(0.0));
    let start = session.freeze();
    publish(&mut renderer, &start, Vec3::ZERO, Vec3::X, 4096);

    let focus = Vec3::new(0.25, 0.0, 0.0);
    let start_camera = renderer
        .stream_step(&start.scene, focus, Vec3::X, 1.0, 4096)
        .unwrap();
    assert!(start_camera.baked > 0);
    assert!(start_camera.published.is_none());

    assert!(session.replace_transient(handle, EditOp::Subtract, cut(0.25)));
    let target = session.freeze();
    publish(&mut renderer, &target, focus, focus + Vec3::X, 4096);
    assert_eq!(renderer.stream().unwrap().clipmap().focus(), Vec3::ZERO);
    assert!(renderer.stream().unwrap().parked_camera_bricks() > 0);

    let cam = camera(Vec3::new(0.25, 3.0, 3.0), Vec3::new(0.15, 1.0, 0.0));
    for expected_focus in [Vec3::ZERO, focus] {
        for _ in 0..32 {
            if renderer.stream().unwrap().clipmap().focus() == expected_focus {
                break;
            }
            let step = renderer
                .stream_step(&target.scene, focus, Vec3::X, 1.0, 4096)
                .unwrap();
            assert!(step.failed.is_none());
        }
        assert_eq!(renderer.stream().unwrap().clipmap().focus(), expected_focus);
        assert_eq!(renderer.revision_number(), target.number);
        renderer
            .render(&cam, &settings(96, 72), DebugView::Shaded)
            .unwrap();
        let actual = renderer.read_frame().unwrap();
        let expected =
            fresh_stream_scene(&ctx, &target.scene, expected_focus, 3, 8.0, 96, 72, &cam);
        compare_frames(&actual, &expected, 0.999);
    }
    let stream = renderer.stream().unwrap();
    assert_eq!(stream.stats().camera_rebases, 1);
    assert!(!stream.has_pending_work());
    stream.validate_published().unwrap();
}

#[test]
fn gpu_coarse_sphere_edit_preserves_every_brick_against_a_fresh_bake() {
    let ctx = context();
    let eye = Vec3::ZERO;
    let base = Node::translate(
        Vec3::new(0.0, -32.5, 0.0),
        Node::cuboid(Vec3::new(156.0, 32.0, 156.0)),
    );
    // Exercise the production 64 m coarse lattice in a compact fixture.
    let clipmap = Clipmap::around(
        ClipmapConfig {
            coverage: Coverage::RingRegions(2),
            ..config(2, 2048.0)
        },
        eye,
    )
    .expect("clipmap");
    let plan = ClipmapPlan::plan(&base, clipmap, atlas_capacity(512)).expect("initial plan");
    let config = ClipmapRenderConfig {
        normals: sdf_gpu::ClipmapNormalSource::Field,
        ..render_config(64, 48, 1.0)
    };
    let mut session = EditSession::new(base.clone()).expect("session");
    let mut renderer =
        ClipmapRenderer::new_streaming(ctx.device(), ctx.queue(), &base, plan, config)
            .expect("streaming renderer");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(0.0, 7.0, 0.0), Node::sphere(0.5)),
    );
    let revision = session.freeze();
    let coarse = 1;
    let fallback = 2;
    let old_cells = renderer
        .stream()
        .unwrap()
        .published_cells(coarse)
        .unwrap()
        .to_vec();
    publish(&mut renderer, &revision, eye, -Vec3::Z, 4096);
    let stream = renderer.stream().unwrap();
    let clipmap = stream.clipmap().clone();
    assert_eq!(clipmap.level(coarse as u32).unwrap().brick_size(), 64.0);
    assert_eq!(clipmap.world_fallback().unwrap().brick_size(), 64.0);
    let coarse_cells = stream.published_cells(coarse).unwrap();
    assert!(
        coarse_cells
            .iter()
            .zip(&old_cells)
            .any(|(&new, &old)| new == old && new < UNRESOLVED_SLOT),
        "the edit must reuse some coarse bricks"
    );
    assert!(
        coarse_cells
            .iter()
            .zip(&old_cells)
            .any(|(&new, &old)| new != old && new < UNRESOLVED_SLOT),
        "the edit must bake some coarse bricks"
    );
    let mut streamed_bricks = Vec::new();
    for level in [coarse, fallback] {
        for (cell, &slot) in stream.published_cells(level).unwrap().iter().enumerate() {
            if slot < UNRESOLVED_SLOT {
                let payload = renderer.read_brick(slot).expect("streamed brick");
                streamed_bricks.push((level as u32, cell as u32, payload));
            }
        }
    }
    drop(renderer);

    let plan =
        ClipmapPlan::plan(&revision.scene, clipmap, atlas_capacity(512)).expect("fresh plan");
    let fresh_count = plan.levels[coarse].slots() + plan.levels[fallback].slots();
    assert_eq!(streamed_bricks.len(), fresh_count, "coarse occupancy");
    let mut fresh = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &revision.list,
        &revision.index,
        plan,
        config,
    )
    .expect("fresh renderer");
    fresh.build().expect("fresh bake");
    for (level, cell, actual) in streamed_bricks {
        let coords = (
            cell % BRICK_GRID,
            cell / BRICK_GRID % BRICK_GRID,
            cell / BRICK_GRID.pow(2),
        );
        let slot = fresh
            .slot_of(level, coords)
            .expect("fresh brick is occupied");
        let expected = fresh.read_brick(slot).expect("fresh brick");
        assert_eq!(
            actual.1.to_bits(),
            expected.1.to_bits(),
            "level {level} cell {cell} scale"
        );
        assert!(
            actual.0 == expected.0,
            "level {level} cell {cell} distance bytes"
        );
    }
}

#[test]
fn gpu_sliced_model_preview_swaps_only_when_complete_and_matches_a_single_dispatch() {
    use sdf_gpu::ModelPreviewQuality::{Interactive, Progressive};
    let ctx = context();
    let base = Node::sphere(0.65);
    let cam = camera(Vec3::Z * 2.7, Vec3::ZERO);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, Vec3::ZERO, 2, 4.),
        render_config(240, 180, 1.),
    )
    .unwrap();
    let bounds = Aabb::from_center_half(Vec3::ZERO, Vec3::new(1.3, 1.1, 1.05));
    let candidate = EditList::new(Node::translate(Vec3::X * 0.21, Node::sphere(0.79)));
    let depth = |r: &ClipmapRenderer| {
        r.render(&cam, &settings(240, 180), DebugView::Shaded)
            .unwrap();
        r.read_frame().unwrap().gbuffer.depth
    };
    let full = renderer
        .preview_model_region(&candidate, bounds, cam, Interactive(96u32.pow(3)))
        .unwrap();
    let expected = depth(&renderer);
    let quick = renderer
        .preview_model_region(&candidate, bounds, cam, Progressive)
        .unwrap();
    assert!(quick < full);
    let initial = depth(&renderer);
    assert_ne!(initial, expected);
    assert_eq!(renderer.advance_model_preview(), Some(false));
    assert_eq!(depth(&renderer), initial);
    // Replacing a half-written tile must start the next job at slice zero.
    let other = EditList::new(Node::sphere(0.8));
    renderer
        .preview_model_region(&other, bounds, cam, Progressive)
        .unwrap();
    assert_eq!(renderer.advance_model_preview(), Some(false));
    renderer
        .preview_model_region(&candidate, bounds, cam, Progressive)
        .unwrap();
    let mut slices = 0;
    while let Some(ready) = renderer.advance_model_preview() {
        slices += 1;
        assert!(slices <= 24);
        if ready {
            break;
        }
    }
    assert!(slices > 1);
    assert_eq!(renderer.advance_model_preview(), None);
    assert_eq!(depth(&renderer), expected);
}

#[test]
fn gpu_add_and_undo_match_a_fresh_build_at_the_same_pose() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let cam = camera(eye, target);
    let (width, height) = (160, 120);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 2, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("initial render");

    let mut session = EditSession::new(base.clone()).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 1.0, 2.0), Node::sphere(0.8)),
    );
    let add = session.freeze();
    assert_eq!(add.scope, RevisionScope::Local);
    let step = publish(&mut renderer, &add, eye, target, 4096);
    assert!(step.stream.rebaked > 0, "the add rebaked no brick");
    assert_eq!(step.detail_remaining, 0);
    let publication = step.published.as_ref().expect("add publication");
    assert!(!publication.edit_patches.is_empty());
    assert!(publication.upload_bytes < u64::from(BRICK_GRID.pow(3) * 4));
    let gpu_maps = renderer.read_maps().expect("GPU pointer maps");
    let stream = renderer.stream().unwrap();
    for (level, gpu_level) in gpu_maps
        .chunks_exact(BRICK_GRID.pow(3) as usize)
        .enumerate()
    {
        assert_eq!(gpu_level, stream.published_cells(level).unwrap());
    }
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render add");
    let streamed = renderer.read_frame().expect("streamed frame");
    let fresh = fresh_stream_scene(&ctx, &add.scene, eye, 2, 16.0, width, height, &cam);
    compare_frames(&streamed, &fresh, 0.999);

    // Undo the add: the stream must restore the original field.
    assert!(session.undo());
    let undone = session.freeze();
    assert_eq!(undone.scope, RevisionScope::Local);
    publish(&mut renderer, &undone, eye, target, 4096);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render undo");
    let streamed = renderer.read_frame().expect("undo frame");
    let fresh = fresh_stream_scene(&ctx, &undone.scene, eye, 2, 16.0, width, height, &cam);
    compare_frames(&streamed, &fresh, 0.999);
}

#[test]
fn gpu_dirty_bricks_match_the_cpu_quantisation_oracle() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let (width, height) = (96, 64);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 1, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");

    let mut session = EditSession::new(base.clone()).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 1.0, 2.0), Node::sphere(0.8)),
    );
    let revision = session.freeze();
    publish(&mut renderer, &revision, eye, target, 4096);

    let clip = renderer.stream().expect("stream").clipmap().clone();
    let level0 = *clip.level(0).expect("level 0");
    let domain = level0.domain().expect("domain");
    let edit_box = revision.list.edits()[1]
        .aabb
        .expand(domain.brick_size() * 2.0);
    let mut checked = 0usize;
    let mut boundary_pairs = 0usize;
    for z in 0..64u32 {
        for y in 0..64u32 {
            for x in 0..64u32 {
                let cell = domain.index(x, y, z);
                let brick = domain.brick_aabb(cell);
                if !brick.intersects(&edit_box) {
                    continue;
                }
                let Some(slot) = renderer.slot_of(0, (x, y, z)) else {
                    continue;
                };
                let (bytes, scale) = renderer.read_brick(slot).expect("read brick");
                let step = f64::from(scale) / 255.0;
                compare_brick_to_field(&bytes, scale, &revision.list, |sx, sy, sz| {
                    renderer
                        .sample_position(0, (x, y, z), (sx, sy, sz))
                        .expect("sample position")
                });
                // Adjacent bricks must agree on their duplicated face sample.
                if x + 1 < 64 {
                    if let Some(neighbour) = renderer.slot_of(0, (x + 1, y, z)) {
                        let (next_bytes, next_scale) =
                            renderer.read_brick(neighbour).expect("neighbour brick");
                        let a = renderer
                            .sample_position(0, (x, y, z), (7, 2, 2))
                            .expect("face");
                        let b = renderer
                            .sample_position(0, (x + 1, y, z), (0, 2, 2))
                            .expect("face");
                        assert!((a - b).length() < 1e-6, "face samples disagree");
                        let da = (f64::from(bytes[(7 + 8 * (2 + 8 * 2)) as usize]) / 255.0 - 0.5)
                            * f64::from(scale);
                        let db = (f64::from(next_bytes[(8 * (2 + 8 * 2)) as usize]) / 255.0 - 0.5)
                            * f64::from(next_scale);
                        assert!(
                            (da - db).abs() <= step.max(f64::from(next_scale) / 255.0) + 1e-5,
                            "adjacent bricks disagree at the shared face: {da} vs {db}"
                        );
                        boundary_pairs += 1;
                    }
                }
                checked += 1;
            }
        }
    }
    assert!(checked >= 4, "only {checked} dirty bricks checked");
    assert!(boundary_pairs > 0, "no adjacent dirty bricks to compare");
}

#[test]
fn gpu_pending_edit_keeps_the_previous_publication_visible() {
    let ctx = context();
    if std::env::var("SDF_GPU_CLASSIFY").as_deref() == Ok("on") {
        // The GPU classifier publishes a transaction in one submission; this
        // CPU-path test observes an intermediate pending frame that one classifier submission can skip.
        return;
    }
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let cam = camera(eye, target);
    let (width, height) = (128, 96);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 2, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("initial render");
    let before = renderer.read_frame().expect("initial frame");

    let mut session = EditSession::new(base).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(-3.0, 1.0, 2.0), Node::sphere(0.8)),
    );
    let revision = session.freeze();
    renderer.queue_revision(revision.clone());
    let direction = (target - eye).normalize_or_zero();
    // A one-cell budget cannot finish the revision; the old publication must
    // keep rendering while it prepares.
    let mut pending = None;
    for _ in 0..8 {
        let step = renderer
            .stream_step(&revision.scene, eye, direction, 45.0_f64.to_radians(), 1)
            .expect("step");
        assert!(step.failed.is_none());
        if step.published.is_none() && step.pending > 0 {
            pending = Some(step);
            break;
        }
    }
    assert!(
        pending.is_some(),
        "the edit finished too quickly to observe"
    );
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render pending");
    let still = renderer.read_frame().expect("pending frame");
    assert_eq!(still.gbuffer.hit, before.gbuffer.hit, "pending edit leaked");
    assert_eq!(still.gbuffer.depth, before.gbuffer.depth);
}

#[test]
fn gpu_middle_delete_repacks_the_corpus_and_matches_fresh() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let cam = camera(eye, target);
    let (width, height) = (128, 96);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 2, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    let mut session = EditSession::new(base).expect("session");
    let first = session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 1.0, 2.0), Node::sphere(0.6)),
    );
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(-2.0, 1.0, 2.0), Node::sphere(0.6)),
    );
    let both = session.freeze();
    publish(&mut renderer, &both, eye, target, 4096);

    // Removing a non-trailing union ahead of a later union is one homogeneous
    // batch removal: the dominance proof covers the removed operand. The corpus
    // is still repacked per revision and must not leave a stale tape bound to an
    // old id.
    assert!(session.remove(first));
    let removed = session.freeze();
    assert_eq!(removed.scope, RevisionScope::Batch);
    publish(&mut renderer, &removed, eye, target, 8192);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render removed");
    let streamed = renderer.read_frame().expect("streamed frame");
    let fresh = fresh_stream_scene(&ctx, &removed.scene, eye, 2, 16.0, width, height, &cam);
    compare_frames(&streamed, &fresh, 0.999);
}

#[test]
fn gpu_fine_patch_edit_publishes_maps_and_levels_together() {
    assert_fine_patch_edit_publishes_maps_and_levels_together(EditOp::Subtract);
}

#[test]
fn gpu_smooth_batch_updates_fine_patches_and_levels_together() {
    assert_fine_patch_edit_publishes_maps_and_levels_together(EditOp::SmoothSubtract { k: 0.15 });
}

fn assert_fine_patch_edit_publishes_maps_and_levels_together(cut_op: EditOp) {
    if std::env::var("SDF_GPU_CLASSIFY").as_deref() == Ok("on") {
        // The GPU classifier publishes the whole transaction in one
        // submission; this CPU-path test asserts the chunked pacing that
        // exposes the intermediate fine-patch state.
        return;
    }
    let ctx = context();
    let rail = Node::translate(
        Vec3::new(-4.0, 0.5, -0.1),
        Node::cuboid(Vec3::new(2.0, 0.04, 0.04)),
    );
    let regions = [rail.aabb()];
    let eye = Vec3::new(-4.0, 1.6, 3.0);
    let target = Vec3::new(-4.0, 0.5, 0.0);
    let cam = camera(eye, target);
    let (width, height) = (160, 120);
    let plan = plan_for(&rail, eye, 2, 8.0);
    let mut renderer = ClipmapRenderer::new_refined(
        ctx.device(),
        ctx.queue(),
        &rail,
        plan,
        render_config(width, height, step_scale(&rail)),
        &regions,
        true,
    )
    .expect("refined streaming renderer");
    assert!(renderer.detail_map().is_some());
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("initial render");
    let before = renderer.read_frame().expect("initial frame");
    let before_map = renderer.detail_map().unwrap().to_vec();

    let mut session = EditSession::new(rail.clone()).expect("session");
    if cut_op.blend() > 0.0 {
        session.add(
            EditOp::SmoothUnion { k: 0.08 },
            Node::translate(Vec3::new(-3.6, 0.58, -0.1), Node::sphere(0.15)),
        );
    }
    session.add(
        cut_op,
        Node::translate(Vec3::new(-4.3, 0.5, -0.1), Node::sphere(0.5)),
    );
    let cut = session.freeze();
    assert_eq!(
        cut.scope,
        if cut_op.blend() > 0.0 {
            RevisionScope::Batch
        } else {
            RevisionScope::Local
        }
    );
    renderer.queue_revision(cut.clone());
    let direction = (target - eye).normalize_or_zero();
    // Catch the transaction half-way: the published map and frame must not move.
    let mut observed_pending = false;
    for _ in 0..4000 {
        let step = renderer
            .stream_step(&cut.scene, eye, direction, 45.0_f64.to_radians(), 64)
            .expect("step");
        assert!(step.failed.is_none());
        if step.published.is_none() && (step.pending > 0 || step.detail_remaining > 0) {
            observed_pending = true;
            renderer
                .render(&cam, &settings(width, height), DebugView::Shaded)
                .expect("render pending");
            let pending = renderer.read_frame().expect("pending frame");
            assert_eq!(pending.gbuffer.hit, before.gbuffer.hit);
            assert_eq!(renderer.detail_map().unwrap(), before_map.as_slice());
            break;
        }
        if step.published.is_some() {
            break;
        }
    }
    assert!(observed_pending, "the cut published in one step");
    let published = publish(&mut renderer, &cut, eye, target, 4096);
    assert_eq!(published.detail_remaining, 0);
    assert_ne!(renderer.detail_map().unwrap(), before_map.as_slice());

    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render cut");
    let streamed = renderer.read_frame().expect("streamed frame");

    // A static refined build of the cut scene is the reference. Both render the
    // same field even though the fine slots live in different atlas ranges.
    let _ = compile(&cut.scene).expect("compile");
    let fresh_plan = plan_for(&cut.scene, eye, 2, 8.0);
    let list = EditList::from_node(&cut.scene).expect("list");
    let index = EditIndex::build(&list);
    let fresh = ClipmapRenderer::new_refined(
        ctx.device(),
        ctx.queue(),
        &cut.scene,
        fresh_plan,
        render_config(width, height, step_scale(&cut.scene)),
        &regions,
        false,
    )
    .expect("fresh refined");
    fresh
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("fresh render");
    let reference = fresh.read_frame().expect("fresh frame");
    compare_frames(&streamed, &reference, 0.99);
    let _ = (list, index);
}

#[test]
fn gpu_refused_edit_keeps_the_published_stack_and_reports_failure() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let cam = camera(eye, target);
    let (width, height) = (96, 64);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 2, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    // A conservative revision needs a replacement slot for every resident
    // brick. Demand more headroom than the atlas has so the stream refuses it
    // before staging, with nothing published.
    renderer.set_edit_headroom(1_000_000);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("initial render");
    let before = renderer.read_frame().expect("initial frame");
    let before_revision = renderer.revision_number();

    let mut session = EditSession::new(base).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 1.0, 2.0), Node::sphere(0.6)),
    );
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(-2.0, 1.0, 2.0), Node::sphere(0.6)),
    );
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(0.0, 1.0, 2.0), Node::sphere(0.3)),
    );
    session.freeze();
    let first = session.handles().next().expect("first handle");
    assert!(session.remove(first));
    let revision = session.freeze();
    assert_eq!(
        revision.scope,
        RevisionScope::Conservative,
        "a later subtraction keeps the removal out of the batch tier"
    );

    renderer.queue_revision(revision.clone());
    let direction = (target - eye).normalize_or_zero();
    let mut failed = None;
    for _ in 0..16 {
        let step = renderer
            .stream_step(&revision.scene, eye, direction, 45.0_f64.to_radians(), 256)
            .expect("step");
        if step.failed.is_some() {
            failed = step.failed;
            break;
        }
        if step.published.is_some() {
            break;
        }
    }
    assert!(failed.is_some(), "the undersized edit was not refused");
    assert!(
        renderer.failed_reason().is_some(),
        "the failure should be retryable"
    );
    assert_eq!(renderer.revision_number(), before_revision);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render after refusal");
    let after = renderer.read_frame().expect("after frame");
    assert_eq!(after.gbuffer.hit, before.gbuffer.hit, "refusal leaked");
    assert_eq!(after.gbuffer.depth, before.gbuffer.depth);
    // Once the pressure is gone, the retry can publish.
    renderer.set_edit_headroom(0);
    assert!(renderer.retry_failed_edit());
    let published = publish(&mut renderer, &revision, eye, target, 8192);
    assert_eq!(published.revision, revision.number);
}

#[test]
fn gpu_rejected_target_retry_bakes_the_new_field_not_the_rejected_one() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let cam = camera(eye, target);
    let (width, height) = (128, 96);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 2, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    let mut session = EditSession::new(base).expect("session");
    let mover = session.add(
        EditOp::Union,
        Node::translate(Vec3::new(1.5, 1.0, 2.0), Node::sphere(0.4)),
    );
    // A later subtraction keeps the mover out of the batch tier, so the retry
    // exercises the conservative replacement path.
    session.add(
        EditOp::Subtract,
        Node::translate(Vec3::new(-2.0, 1.0, 2.0), Node::sphere(0.3)),
    );
    let initial = session.freeze();
    publish(&mut renderer, &initial, eye, target, 4096);
    let published = renderer.published_revision_ref().expect("published");

    // Prepare target A, then refuse it before publication.
    session.replace(
        mover,
        EditOp::Union,
        Node::translate(Vec3::new(1.5, 1.0, 2.0), Node::sphere(0.8)),
    );
    let rejected = session.freeze();
    assert_eq!(rejected.scope, RevisionScope::Conservative);
    renderer.set_edit_headroom(1_000_000);
    renderer.queue_revision(rejected.clone());
    let direction = (target - eye).normalize_or_zero();
    let mut failed = None;
    for _ in 0..32 {
        let step = renderer
            .stream_step(&rejected.scene, eye, direction, 45.0_f64.to_radians(), 256)
            .expect("step");
        if step.failed.is_some() {
            failed = step.failed;
            break;
        }
    }
    assert!(
        failed.is_some(),
        "the forced-headroom target was not refused"
    );
    assert_eq!(renderer.revision_number(), published.number);

    // Rebase on the published revision and prepare a different target B.
    assert!(session.restore_from_revision(&published), "rebase failed");
    session.replace(
        mover,
        EditOp::Union,
        Node::translate(Vec3::new(1.5, 1.0, 2.0), Node::sphere(1.1)),
    );
    let retry = session.freeze();
    assert!(
        retry.number > rejected.number,
        "revision identity was reused"
    );
    assert_eq!(
        session.edit(mover).expect("mover").1,
        &Node::translate(Vec3::new(1.5, 1.0, 2.0), Node::sphere(1.1)),
        "the retry did not carry the new field"
    );
    assert_ne!(
        session.edit(mover).expect("mover").1,
        &Node::translate(Vec3::new(1.5, 1.0, 2.0), Node::sphere(0.8)),
        "the retry still carried the rejected field"
    );
    renderer.set_edit_headroom(0);
    renderer.clear_failed_reason();
    publish(&mut renderer, &retry, eye, target, 8192);
    renderer
        .render(&cam, &settings(width, height), DebugView::Shaded)
        .expect("render retry");
    let streamed = renderer.read_frame().expect("streamed frame");
    let fresh = fresh_stream_scene(&ctx, &retry.scene, eye, 2, 16.0, width, height, &cam);
    compare_frames(&streamed, &fresh, 0.999);
}

#[test]
fn gpu_held_brush_backlog_publishes_every_revision_in_order() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let (width, height) = (160, 120);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 3, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    let mut session = EditSession::new(base).expect("session");

    // Held-brush input: author and queue every stamp before the first one
    // publishes, so the stream carries a real backlog.
    let mut revisions = Vec::new();
    for i in 0..6 {
        let at = Vec3::new(-0.75 + i as f64 * 0.3, 1.0, 0.0);
        session.add(EditOp::Union, Node::translate(at, Node::sphere(0.16)));
        let revision = session.freeze();
        assert!(
            renderer.queue_revision(revision.clone()),
            "held-brush stamp {i} was not queued"
        );
        revisions.push(revision);
    }

    for (i, revision) in revisions.iter().enumerate() {
        let step = publish(&mut renderer, revision, eye, target, 4096);
        let published = step.published.as_ref().expect("publication");
        assert_eq!(
            published.revision, revision.number,
            "held-brush stamp {i} published out of order"
        );
    }
    assert_eq!(
        renderer.revision_number(),
        revisions.last().expect("stamps").number
    );
    renderer.validate_stream().expect("valid held-brush stream");
}

#[test]
fn gpu_classifier_publishes_dirty_bricks_that_match_the_field() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let (width, height) = (96, 64);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 1, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    renderer
        .set_classify_mode(sdf_gpu::ClassifyMode::On)
        .expect("enable GPU classifier");

    let mut session = EditSession::new(base.clone()).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 1.0, 6.0), Node::sphere(0.8)),
    );
    let revision = session.freeze();
    let step = publish(&mut renderer, &revision, eye, target, 4096);
    assert!(
        step.published.is_some(),
        "GPU classification did not publish"
    );
    assert!(step.failed.is_none(), "stream failed: {:?}", step.failed);
    assert!(step.baked > 0, "GPU classification baked no bricks");

    let clip = renderer.stream().expect("stream").clipmap().clone();
    let level0 = *clip.level(0).expect("level 0");
    let domain = level0.domain().expect("domain");
    let edit_box = revision
        .list
        .edits()
        .last()
        .expect("added edit")
        .aabb
        .expand(domain.brick_size() * 2.0);
    let mut checked = 0usize;
    for z in 0..64u32 {
        for y in 0..64u32 {
            for x in 0..64u32 {
                let cell = domain.index(x, y, z);
                let brick = domain.brick_aabb(cell);
                if !brick.intersects(&edit_box) {
                    continue;
                }
                let Some(slot) = renderer.slot_of(0, (x, y, z)) else {
                    continue;
                };
                let (bytes, scale) = renderer.read_brick(slot).expect("read brick");
                compare_brick_to_field(&bytes, scale, &revision.list, |sx, sy, sz| {
                    renderer
                        .sample_position(0, (x, y, z), (sx, sy, sz))
                        .expect("sample position")
                });
                checked += 1;
            }
        }
    }
    assert!(checked >= 4, "only {checked} dirty bricks checked");
    renderer.validate_stream().expect("valid classified stream");
}

#[test]
fn gpu_classifier_shadow_agrees_with_the_cpu_plan() {
    let ctx = context();
    let base = scene();
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let target = Vec3::ZERO;
    let (width, height) = (96, 64);
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, eye, 1, 16.0),
        render_config(width, height, step_scale(&base)),
    )
    .expect("streaming renderer");
    renderer
        .set_classify_mode(sdf_gpu::ClassifyMode::Shadow)
        .expect("enable shadow classifier");

    let mut session = EditSession::new(base.clone()).expect("session");
    session.add(
        EditOp::Union,
        Node::translate(Vec3::new(2.0, 1.0, 6.0), Node::sphere(0.8)),
    );
    let revision = session.freeze();
    let step = publish(&mut renderer, &revision, eye, target, 4096);
    assert!(
        step.published.is_some(),
        "shadow transaction did not publish"
    );
    assert!(step.baked > 0, "shadow transaction baked no bricks");
    assert!(step.failed.is_none(), "stream failed: {:?}", step.failed);
    let stats = renderer.stats();
    assert!(
        stats.classify_jobs > 0,
        "shadow mode classified no bricks, so it compared nothing"
    );
    assert_eq!(
        stats.classify_false_negatives, 0,
        "shadow classifier dropped {} CPU-planned bricks",
        stats.classify_false_negatives
    );
    renderer.validate_stream().expect("valid shadowed stream");
}

#[test]
fn gpu_incremental_bake_preserves_surface_materials_and_history() {
    use sdf_core::Material;
    use sdf_gpu::{ClipmapMaterialSampling, ClipmapNormalSource};

    let ctx = context();
    let base = Node::sphere(1.0);
    let list = EditList::from_node(&base).unwrap();
    let eye = Vec3::new(0.0, 0.0, 3.0);
    let cam = camera(eye, Vec3::ZERO);
    let (width, height) = (128, 96);
    for (sampling, deformed) in [
        (ClipmapMaterialSampling::Reduced, false),
        (ClipmapMaterialSampling::Geometry, false),
        (ClipmapMaterialSampling::Reduced, true),
        (ClipmapMaterialSampling::Geometry, true),
    ] {
        let atlas_side = if deformed { 192 } else { 128 };
        let make = || {
            let clipmap = Clipmap::around(config(1, 8.0), eye).unwrap();
            let plan = ClipmapPlan::plan(&base, clipmap, atlas_capacity(atlas_side)).unwrap();
            ClipmapRenderer::new_baked_list(
                ctx.device(),
                ctx.queue(),
                &list,
                plan,
                ClipmapRenderConfig {
                    atlas_side,
                    normals: ClipmapNormalSource::Atlas,
                    ..render_config(width, height, 1.0)
                },
                Some(&sdf_platform_native::NATIVE),
                sampling,
            )
            .unwrap()
        };
        let mut full = make();
        let mut cached = make();
        cached.enable_incremental_baking();
        let mut session = EditSession::new(base.clone()).unwrap();
        let copper = session
            .add_material(Material::new([184, 115, 51], 0.9, 0.3))
            .unwrap();
        let paint = session
            .add_material(Material::new([30, 65, 220], 0.1, 0.7))
            .unwrap();
        let sphere = |x, z| Node::translate(Vec3::new(x, 0.0, z), Node::sphere(0.24));
        let add = EditOp::SmoothUnion { k: 0.12 };
        let cut = EditOp::SmoothSubtract { k: 0.08 };
        if deformed {
            // Prime the narrow cache with colored clay. The first sampled
            // warp must preserve those entries and grow up to four layers.
            session.add_with_material(add, sphere(0.0, 1.0), Some(copper));
            let revision = session.freeze();
            publish(&mut full, &revision, eye, Vec3::ZERO, 8192);
            publish(&mut cached, &revision, eye, Vec3::ZERO, 8192);
            let mut partial = 0;
            for dx in [0.09, -0.07, 0.06] {
                let warp =
                    sdf_core::Warp::grab(Vec3::new(0.0, 0.0, 1.0), 0.35, Vec3::new(dx, 0.03, 0.0))
                        .unwrap();
                let before = session.deformation().with_lattice_scale(6);
                let committed = before.appended(warp).consolidated();
                let mut states = vec![before.preview(warp), committed.clone()];
                if dx < 0.0 {
                    states.extend([before, committed]); // undo and redo the second Grab
                }
                for state in states {
                    assert!(session.set_deformation(state));
                    let revision = session.freeze();
                    publish(&mut full, &revision, eye, Vec3::ZERO, 8192);
                    let step = publish(&mut cached, &revision, eye, Vec3::ZERO, 8192);
                    partial += step
                        .bake_levels
                        .iter()
                        .map(|l| l.partial_bricks)
                        .sum::<usize>();
                    for renderer in [&mut full, &mut cached] {
                        renderer
                            .render(&cam, &settings(width, height), DebugView::Shaded)
                            .unwrap();
                    }
                    let a = full.read_frame().unwrap();
                    let b = cached.read_frame().unwrap();
                    if a.gbuffer != b.gbuffer {
                        let x = &a.gbuffer;
                        let y = &b.gbuffer;
                        eprintln!(
                            "hits changed {} depths changed {} normals changed {} pixels changed {} max diff {}",
                            x.hit.iter().zip(&y.hit).filter(|(a, b)| a != b).count(),
                            x.depth.iter().zip(&y.depth).filter(|(a, b)| a != b).count(),
                            x.normal
                                .iter()
                                .zip(&y.normal)
                                .filter(|(a, b)| a != b)
                                .count(),
                            a.image
                                .pixels
                                .iter()
                                .zip(&b.image.pixels)
                                .filter(|(a, b)| a != b)
                                .count(),
                            x.depth
                                .iter()
                                .zip(&y.depth)
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max)
                        );
                    }
                    assert!(
                        a.gbuffer == b.gbuffer,
                        "surface mismatch on Grab {}",
                        revision.number
                    );
                    assert!(
                        a.image.pixels == b.image.pixels,
                        "shading mismatch on Grab {}",
                        revision.number
                    );
                }
            }
            assert!(partial > 0, "Grabs never reused an unchanged sample region");
        }
        let mut snapshots = Vec::new();
        for n in 0..8 {
            match n {
                0 => {
                    session.add(add, sphere(-0.15, 1.0));
                }
                1 => {
                    session.add_with_material(add, sphere(-0.08, 1.05), Some(copper));
                }
                2 => {
                    session.add_with_material(add, sphere(0.08, 1.05), Some(paint));
                }
                3 | 5 => {
                    session.add(cut, sphere(0.0, 1.32));
                }
                4 | 6 => assert!(session.undo()),
                _ => {
                    session.add(EditOp::Union, sphere(0.12, 1.19));
                }
            }
            let revision = session.freeze();
            publish(&mut full, &revision, eye, Vec3::ZERO, 8192);
            let step = publish(&mut cached, &revision, eye, Vec3::ZERO, 8192);
            let reused: usize = step.bake_levels.iter().map(|l| l.reused_refs).sum();
            if matches!(n, 2 | 3 | 5 | 7) || (deformed && n <= 1) {
                assert!(reused > 0, "no cache hit on edit {n}");
            } else {
                assert_eq!(reused, 0, "stale prefix at edit {n}");
            }
            for renderer in [&mut full, &mut cached] {
                renderer
                    .render(&cam, &settings(width, height), DebugView::Shaded)
                    .unwrap();
            }
            let a = full.read_frame().unwrap();
            let b = cached.read_frame().unwrap();
            assert!(a.gbuffer == b.gbuffer, "surface mismatch on edit {n}");
            assert!(
                a.image.pixels == b.image.pixels,
                "shading mismatch on edit {n}"
            );
            if n == 4 || n == 6 {
                assert!(b.image.pixels == snapshots[2]);
            }
            if n == 5 {
                assert!(b.image.pixels == snapshots[3]);
            }
            if n == 3 {
                assert!(b.image.pixels != snapshots[2]);
            }
            snapshots.push(b.image.pixels);

            // Sample dirty cells around the brush, including the halo-derived normals.
            let cells = &step.published.as_ref().unwrap().dirty_cells;
            let mut checked = 0;
            for &(level, [x, y, z]) in cells {
                let Some(slot) = full.slot_of(level, (x, y, z)) else {
                    continue;
                };
                let other = cached.slot_of(level, (x, y, z)).unwrap();
                assert_eq!(
                    full.read_brick(slot).unwrap(),
                    cached.read_brick(other).unwrap()
                );
                assert_eq!(
                    full.read_sample_bounds(slot).unwrap(),
                    cached.read_sample_bounds(other).unwrap()
                );
                assert_eq!(
                    full.read_brick_normals(slot).unwrap(),
                    cached.read_brick_normals(other).unwrap()
                );
                if n > 0 {
                    assert_eq!(
                        full.read_material_brick(slot).unwrap(),
                        cached.read_material_brick(other).unwrap()
                    );
                }
                checked += 1;
                if checked == 3 {
                    break;
                }
            }
            assert!(checked > 0, "no resident dirty cells on edit {n}");
        }
    }
}

#[test]
fn gpu_part_bricks_and_displacement_match_direct_preview_after_a_move() {
    use sdf_core::{
        Warp,
        model::{LocalEdit, Model},
    };
    use sdf_gpu::{ModelPreviewQuality::Progressive, plan_part_bricks, plan_part_warps};
    let model = Model::from_json(r#"{"version":1,"parts":[
        {"id":"face","shape":"group","center":[0.12,0,0],"rotate":[0,11,0],"parts":[
            {"id":"base","shape":"sphere","radius":0.65},
            {"id":"eye","shape":"sphere","center":[0.2,0.2,0.53],"mirror":"x","op":"cut","radius":0.14,"blend":0.04},
            {"id":"nose","shape":"sphere","center":[0,0,0.58],"radius":0.2,"blend":0.07}
        ]}
    ]}"#).unwrap();
    let p = Vec3::Z * 0.68;
    let pull = LocalEdit::warp(Warp::grab(p, 0.57, Vec3::X * 0.13).unwrap());
    let after = model.sculpted("face", &[pull.clone(), pull]).unwrap();
    let moved = after.patch(&[("face.center.0".into(), -0.12)]).unwrap();
    assert_ne!(after.to_json(), moved.to_json());
    assert_eq!(
        model.part_brick_source("face"),
        moved.part_brick_source("face")
    );
    let candidate = moved.compile().unwrap();
    let ctx = context();
    let base = model.compile().unwrap().to_node();
    let cam = camera(Vec3::Z * 2.7, Vec3::ZERO);
    let mut r = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, Vec3::ZERO, 2, 4.),
        render_config(240, 180, 1.),
    )
    .unwrap();
    let bounds = Aabb::from_center_half(Vec3::ZERO, Vec3::splat(1.05));
    let render = |r: &mut ClipmapRenderer| {
        assert_eq!(
            r.preview_part_region(&candidate, bounds, cam, Progressive)
                .unwrap(),
            0
        );
        r.render(&cam, &settings(240, 180), DebugView::Shaded)
            .unwrap();
        r.read_frame().unwrap().gbuffer
    };
    let direct = render(&mut r);
    let bricks = plan_part_bricks(&model, "face", 0.018).unwrap();
    assert!(r.prepare_part_bricks(&model, "face", &bricks));
    assert!(!r.bake_part_bricks().unwrap().2);
    assert!(!r.part_bricks_active());
    while r.bake_part_bricks().is_some() {}
    let warps = plan_part_warps(&after, "face", 0.018);
    assert!(r.install_part_warps(&after, "face", &warps));
    let cached = render(&mut r);
    assert!(r.part_bricks_active());
    let mut errors = Vec::new();
    let mut changed = 0;
    for (i, &hit) in direct.hit.iter().enumerate() {
        if hit != cached.hit[i] {
            changed += 1;
        } else if hit != 0 {
            errors.push((direct.depth[i] - cached.depth[i]).abs());
        }
    }
    errors.sort_by(|a, b| a.total_cmp(b));
    assert!(
        errors.len() > 5000 && changed < 50,
        "{} hits, {changed} silhouette changes",
        errors.len()
    );
    assert!(errors[errors.len() * 99 / 100] < 0.012);
    assert!(r.prepare_part_bricks(&moved, "face", &bricks));
    assert!(r.bake_part_bricks().is_none());

    // A changed descendant must miss even when the target ID is unchanged.
    // Undo while that replacement is baking still has the previous field.
    let edited = moved.patch(&[("nose.radius".into(), 0.13)]).unwrap();
    let next = plan_part_bricks(&edited, "face", 0.018).unwrap();
    assert!(r.prepare_part_bricks(&edited, "face", &next));
    assert!(!r.bake_part_bricks().unwrap().2);
    r.preview_part_region(&edited.compile().unwrap(), bounds, cam, Progressive)
        .unwrap();
    assert!(!r.part_bricks_active());
    assert!(r.prepare_part_bricks(&moved, "face", &bricks));
    assert!(r.bake_part_bricks().is_none());
    let restored = render(&mut r);
    assert!(r.part_bricks_active());
    assert_eq!(cached.depth, restored.depth);
}

#[test]
fn gpu_progressive_part_surface_matches_direct_and_never_exposes_partial_bricks() {
    use sdf_core::{
        Symmetry, Warp,
        model::{LocalEdit, Model},
    };
    use sdf_gpu::{ModelPreviewQuality::Progressive, plan_part_bricks};
    let model=Model::from_json(r#"{"version":1,"parts":[
        {"id":"face","shape":"group","center":[0.04,0,0],"rotate":[0,11,0],"parts":[
            {"id":"base","shape":"sphere","radius":0.65},
            {"id":"eye","shape":"sphere","center":[0.2,0.2,0.53],"mirror":"x","op":"cut","radius":0.14,"blend":0.04},
            {"id":"nose","shape":"sphere","center":[0,0,0.58],"radius":0.2,"blend":0.07}
        ]}
    ]}"#).unwrap();
    let p = Vec3::Z * 0.68;
    let pull = LocalEdit::warp(Warp::grab(p, 0.58, Vec3::X * 0.085).unwrap());
    let mirror = Symmetry::new(1, Vec3::X * 0.03).unwrap();
    let cut = LocalEdit::dab(
        p + Vec3::X * 0.14,
        0.11,
        EditOp::SmoothSubtract { k: 0.03 },
        mirror,
    );
    let pinch = LocalEdit::warp(Warp::pinch(p, 0.44, Vec3::Z, 0.13).unwrap());
    let reflected = LocalEdit::warp(
        Warp::grab(p + Vec3::X * 0.18, 0.36, -Vec3::Y * 0.05)
            .unwrap()
            .with_symmetry(mirror)
            .unwrap(),
    );
    let first = model
        .sculpted("face", &[pull.clone(), cut, pinch, reflected])
        .unwrap();
    let second = first.sculpted("face", std::slice::from_ref(&pull)).unwrap();
    let moved = second.patch(&[("face.center.0".into(), -0.08)]).unwrap();
    let ctx = context();
    let base = model.compile().unwrap().to_node();
    let cam = camera(Vec3::Z * 2.7, Vec3::ZERO);
    let mut r = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &base,
        plan_for(&base, Vec3::ZERO, 2, 4.),
        render_config(240, 180, 1.),
    )
    .unwrap();
    let bounds = Aabb::from_center_half(Vec3::ZERO, Vec3::splat(1.05));
    let render = |r: &mut ClipmapRenderer, m: &Model| {
        assert_eq!(
            r.preview_part_region(&m.compile().unwrap(), bounds, cam, Progressive)
                .unwrap(),
            0
        );
        r.render(&cam, &settings(240, 180), DebugView::Shaded)
            .unwrap();
        r.read_frame().unwrap().gbuffer
    };
    let direct = render(&mut r, &moved);
    let words = plan_part_bricks(&model, "face", 0.018).unwrap();
    assert!(r.prepare_part_bricks(&model, "face", &words));
    r.request_part_surface(&first, "face");
    assert!(r.bake_part_surface().is_none());
    while r.bake_part_bricks().is_some() {}
    assert!(!r.bake_part_surface().unwrap().3);
    render(&mut r, &moved);
    assert_eq!(r.part_surface_edits(), 0);
    // New input queues the next prefix without restarting this generation.
    r.request_part_surface(&second, "face");
    while !r.bake_part_surface().unwrap().3 {}
    let live = render(&mut r, &moved);
    assert_eq!(r.part_surface_edits(), 4);
    assert!(!r.bake_part_surface().unwrap().3);
    assert_eq!(render(&mut r, &moved).depth, live.depth);
    r.request_part_surface(&first, "face");
    assert!(r.bake_part_surface().is_none());
    r.request_part_surface(&moved, "face");
    while r.bake_part_surface().is_some() {}
    let baked = render(&mut r, &moved);
    assert_eq!(r.part_surface_edits(), 5);
    for actual in [live, baked] {
        let mut errors = Vec::new();
        let mut norms = Vec::new();
        let mut changed = 0;
        for (i, &hit) in direct.hit.iter().enumerate() {
            if hit != actual.hit[i] {
                changed += 1;
            } else if hit != 0 {
                errors.push((direct.depth[i] - actual.depth[i]).abs());
                let dot = (0..3)
                    .map(|j| direct.normal[i][j] * actual.normal[i][j])
                    .sum::<f32>();
                norms.push(dot);
            }
        }
        errors.sort_by(|a, b| a.total_cmp(b));
        norms.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "{} hits, {changed} silhouette changes, depth p99 {}, normal dot p05 {}",
            errors.len(),
            errors[errors.len() * 99 / 100],
            norms[norms.len() / 20]
        );
        assert!(errors.len() > 5000 && changed < 50);
        assert!(errors[errors.len() * 99 / 100] < 0.012 && norms[norms.len() / 20] > 0.97);
    }
    let different = moved.patch(&[("nose.radius".into(), 0.15)]).unwrap();
    render(&mut r, &different);
    assert_eq!(r.part_surface_edits(), 0);
    // A cold long layer starts as a temporary grid. Its exact candidate
    // can upgrade on release without another input event or a new revision.
    let mut pulls = Vec::new();
    for i in 0..20 {
        let sign = if i % 2 == 0 { 1. } else { -1. };
        let center = p + Vec3::X * (0.075 * sign);
        pulls.push(LocalEdit::warp(
            Warp::grab(center, 0.5, Vec3::X * (0.21 * sign)).unwrap(),
        ));
    }
    let long = model.sculpted("face", &pulls).unwrap();
    let list = long.compile().unwrap();
    assert!(
        r.preview_part_region(&list, bounds, cam, Progressive)
            .unwrap()
            > 0
    );
    r.retain_sculpt_volume_for_commit(r.published_revision_ref().unwrap());
    r.request_part_surface(&long, "face");
    assert!(!r.upgrade_part_preview());
    while r.bake_part_surface().is_some() {}
    assert!(r.upgrade_part_preview());
    assert_eq!(r.part_surface_edits(), 20);
    assert!(r.advance_model_preview().is_none());
    r.render(&cam, &settings(240, 180), DebugView::Shaded)
        .unwrap();
    let result = r.read_frame().unwrap().gbuffer;
    let mut residuals = Vec::new();
    for (i, &hit) in result.hit.iter().enumerate() {
        if hit == 0 {
            continue;
        }
        let ray = cam.ray(
            ((i % 240) as f64 + 0.5) / 240.,
            ((i / 240) as f64 + 0.5) / 180.,
            240. / 180.,
        );
        let q = ray.at(result.depth[i] as f64);
        if q.distance(p) < 0.48 {
            residuals.push(list.eval(q).abs());
        }
    }
    residuals.sort_by(|a, b| a.total_cmp(b));
    assert!(residuals.len() > 1000);
    let p99 = residuals[residuals.len() * 99 / 100];
    eprintln!(
        "20 pulls: {} affected hits, field residual p99 {p99}",
        residuals.len()
    );
    assert!(p99 < 0.018);
    render(&mut r, &model);
    assert_eq!(r.part_surface_edits(), 0);
}
