//! Progressive clipmap recentering on the GPU: edge bakes land in reused atlas
//! slots, and the published stack keeps rendering until the new grid is ready.

use sdf_core::brickmap::BRICK_GRID;
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::revision::EditSession;
use sdf_core::{Camera, Node, RenderSettings, Tape, Vec3, Warp, compile};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, GpuTeacher};

fn context() -> GpuContext {
    GpuContext::new().expect("GPU context")
}

fn scene() -> Node {
    Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ])
}

fn config() -> ClipmapConfig {
    ClipmapConfig {
        base_extent: 16.0,
        levels: 2,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    }
}

fn render_config(step_scale: f32) -> ClipmapRenderConfig {
    ClipmapRenderConfig {
        width: 160,
        height: 120,
        atlas_side: 512,
        step_scale,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    }
}

fn settings() -> RenderSettings {
    RenderSettings {
        width: 160,
        height: 120,
        max_steps: 128,
        epsilon: 0.002,
        max_distance: 60.0,
    }
}

fn camera(eye: Vec3) -> Camera {
    Camera {
        eye,
        target: Vec3::new(0.0, 0.0, 0.0),
        up: Vec3::Y,
        fov_y: 45.0_f64.to_radians(),
    }
}

#[test]
fn gpu_l0_regions_replace_l1_fallback_without_dropping_the_surface() {
    let ctx = context();
    let scene = scene();
    let cfg = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        ..config()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(cfg, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut renderer =
        ClipmapRenderer::new_streaming(ctx.device(), ctx.queue(), &scene, plan, render_config(1.0))
            .unwrap();
    let focus = Vec3::X * 4.0;
    let first = renderer
        .stream_step(&scene, focus, Vec3::X, 0.8, 8192)
        .unwrap();
    assert!(first.published.is_some());
    let cam = Camera {
        eye: Vec3::new(9.0, 3.0, 2.0),
        target: Vec3::new(9.0, 0.0, 0.0),
        up: Vec3::Y,
        fov_y: 0.35,
    };
    let sample = |renderer: &ClipmapRenderer, view| {
        renderer.render(&cam, &settings(), view).unwrap();
        let frame = renderer.read_frame().unwrap();
        assert_eq!(frame.gbuffer.hit[frame.gbuffer.index(80, 60)], 1);
        let depth = frame.gbuffer.depth[frame.gbuffer.index(80, 60)];
        assert_eq!(renderer.read_depth_at(80, 60).unwrap(), Some(depth));
        assert_eq!(renderer.read_depth_at(160, 60).unwrap(), None);
        (frame.image.pixel(80, 60), depth)
    };
    let primary_level = |renderer: &ClipmapRenderer| {
        let hits = renderer.trace_primary_hits(&cam, &settings()).unwrap();
        hits[80 + 60 * settings().width].unwrap().level
    };
    let (fallback, depth) = sample(&renderer, DebugView::Level);
    assert!(fallback[0] > fallback[1], "red L1 fallback: {fallback:?}");
    assert_eq!(primary_level(&renderer), 1);

    for _ in 0..60 {
        let step = renderer
            .stream_step(&scene, focus, Vec3::X, 0.8, 4096)
            .unwrap();
        if step.published.as_ref().is_some_and(|p| p.regions.is_some()) {
            let (fine, fine_depth) = sample(&renderer, DebugView::Level);
            if fine[0] == fine[1] {
                assert!((fine_depth - depth).abs() < 0.02);
                assert_eq!(primary_level(&renderer), 0);
                let (update, _) = sample(&renderer, DebugView::BrickUpdates);
                assert!(update[0] != update[1] || update[1] != update[2]);
                renderer.validate_stream().unwrap();
                return;
            }
        }
    }
    panic!("the L0 region did not replace its L1 fallback");
}

#[test]
fn gpu_l0_resolves_while_l1_is_still_using_l2_fallback() {
    assert_regional_fallback(2, 11.0, 17.0, 25.0);
}

#[test]
fn gpu_missing_fine_region_reveals_a_brush_stamp_before_other_regions() {
    let ctx = context();
    let scene = Node::translate(-Vec3::Y * 0.5, Node::cuboid(Vec3::new(24.0, 0.5, 20.0)));
    let cfg = ClipmapConfig {
        levels: 3,
        coverage: Coverage::RingRegions(2),
        ..config()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(cfg, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut renderer =
        ClipmapRenderer::new_streaming(ctx.device(), ctx.queue(), &scene, plan, render_config(1.0))
            .unwrap();
    renderer
        .stream_mut()
        .unwrap()
        .set_prioritize_edit_regions(true);

    let focus = Vec3::X * 11.0;
    let step = |renderer: &mut ClipmapRenderer| {
        for _ in 0..100 {
            let result = renderer
                .stream_step(&scene, focus, -Vec3::X, 0.8, 8192)
                .unwrap();
            assert!(result.failed.is_none(), "{:?}", result.failed);
            if let Some(publication) = result.published {
                return publication;
            }
            if result.baked == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        panic!("no streaming publication");
    };
    assert_eq!(step(&mut renderer).dirty_levels, vec![0, 1]);

    // Place a sphere between L2 samples. The ray initially hits the ground
    // through L2, then hits the small sphere as soon as its L0 region arrives.
    let center = Vec3::new(17.0 + 0.5 / 7.0, 0.3, 2.0 + 0.5 / 7.0);
    let camera = Camera {
        eye: center + Vec3::Y * 2.0,
        target: center,
        up: Vec3::Z,
        fov_y: 0.35,
    };
    let sample = |renderer: &ClipmapRenderer| {
        renderer
            .render(&camera, &settings(), DebugView::Level)
            .unwrap();
        let depth = renderer.read_depth_at(80, 60).unwrap().unwrap();
        let hit = renderer.trace_primary_hits(&camera, &settings()).unwrap()[80 + 60 * 160]
            .expect("visible surface");
        (hit.level, depth)
    };
    let (level, before) = sample(&renderer);
    assert_eq!(level, 2);

    let mut edits = sdf_core::revision::EditSession::new(scene.clone()).unwrap();
    edits.add(
        sdf_core::EditOp::Union,
        Node::translate(center, Node::sphere(0.055)),
    );
    let revision = edits.freeze();
    assert!(renderer.queue_revision(revision.clone()));
    assert!(step(&mut renderer).edited);
    let (level, coarse) = sample(&renderer);
    assert_eq!(level, 2);
    assert!((coarse - before).abs() < 0.04);

    let publication = step(&mut renderer);
    assert_eq!(publication.revision, revision.number);
    let regions = publication.regions.unwrap();
    assert_eq!(regions.level, 0);
    let (level, fine) = sample(&renderer);
    assert_eq!(level, 0);
    assert!(fine < coarse - 0.2, "{fine} versus {coarse}");
    renderer.validate_stream().unwrap();
}

#[test]
fn gpu_lod_handoff_eases_compatible_depths_without_changing_coverage() {
    let ctx = context();
    let scene = Node::sphere(12.0);
    let cfg = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        ..config()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(cfg, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut renderer =
        ClipmapRenderer::new_streaming(ctx.device(), ctx.queue(), &scene, plan, render_config(1.0))
            .unwrap();
    renderer.enable_lod_fade();
    renderer.set_shadows(false);
    let focus = Vec3::X * 4.0;
    let camera = Camera::new(
        Vec3::new(9.8, 11.0, 2.0),
        Vec3::new(9.8, 4.0, 2.0),
        Vec3::Z,
        0.3,
    );
    let settings = settings();
    let capture = |renderer: &ClipmapRenderer| {
        renderer
            .render(&camera, &settings, DebugView::Shaded)
            .unwrap();
        renderer.read_frame().unwrap()
    };

    renderer
        .stream_step(&scene, focus, Vec3::X, 0.8, 8192)
        .unwrap();
    let mut previous = renderer
        .capture_without_lod_fade(&camera, &settings)
        .unwrap();
    for _ in 0..60 {
        let step = renderer
            .stream_step(&scene, focus, Vec3::X, 0.8, 4096)
            .unwrap();
        assert!(step.failed.is_none(), "{:?}", step.failed);
        if step
            .published
            .as_ref()
            .is_none_or(|publication| publication.regions.is_none())
        {
            continue;
        }
        let blended = capture(&renderer);
        let fine = renderer
            .capture_without_lod_fade(&camera, &settings)
            .unwrap();
        assert_eq!(blended.gbuffer.hit, fine.gbuffer.hit);
        let eased = (0..fine.gbuffer.depth.len()).any(|i| {
            let parent_t = previous.gbuffer.depth[i];
            let fine_t = fine.gbuffer.depth[i];
            let blended_t = blended.gbuffer.depth[i];
            previous.gbuffer.hit[i] != 0
                && fine.gbuffer.hit[i] != 0
                && (blended_t - fine_t).abs() > 1e-4
                && (blended_t - parent_t).abs() < 0.5 * (fine_t - parent_t).abs()
        });
        if eased {
            let mut settled = blended;
            for _ in 0..8 {
                settled = capture(&renderer);
            }
            assert_eq!(settled.gbuffer.depth, fine.gbuffer.depth);
            assert_eq!(settled.gbuffer.normal, fine.gbuffer.normal);
            assert_eq!(settled.image.pixels, fine.image.pixels);
            return;
        }
        previous = fine;
    }
    panic!("no compatible handoff moved depth toward its previous surface");
}

#[test]
fn gpu_l0_through_l2_resolve_over_l3_fallback() {
    assert_regional_fallback(3, 27.0, 33.0, 50.0);
}

#[test]
fn gpu_regional_empty_blocks_are_skipped_after_publication() {
    let ctx = context();
    let scene = Node::intersection([Node::sphere(50.0), Node::plane(Vec3::Y, 0.0)]);
    let cfg = ClipmapConfig {
        levels: 4,
        coverage: Coverage::RingRegions(3),
        ..config()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(cfg, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        ClipmapRenderConfig {
            width: 1,
            height: 1,
            normals: sdf_gpu::ClipmapNormalSource::Field,
            ..render_config(1.0)
        },
    )
    .unwrap();
    let focus = Vec3::X * 27.0;
    let first = renderer
        .stream_step(&scene, focus, Vec3::X, 0.8, 8192)
        .unwrap();
    assert!(first.published.unwrap().dirty_levels.contains(&2));

    // The center ray only crosses the entering L2 shell above the surface.
    // Its starting cell is outside the old L2 window and starts unresolved.
    let eye = Vec3::new(44.25, 20.5, 0.5);
    let cam = Camera::new(eye, eye + Vec3::X, Vec3::Y, 0.35);
    let settings = RenderSettings {
        width: 1,
        height: 1,
        max_distance: 12.0,
        ..settings()
    };
    let stream = renderer.stream().unwrap();
    let level = stream.clipmap().level(2).unwrap();
    let cell = level.brick_index(level.brick_coords(eye).unwrap()) as usize;
    let unresolved = sdf_core::UNRESOLVED_SLOT;
    assert_eq!(stream.published_cells(2).unwrap()[cell], unresolved);
    let before = renderer.measure_trace_work(&cam, &settings).unwrap();
    assert_eq!(renderer.read_depth_at(0, 0).unwrap(), None);

    for _ in 0..240 {
        if !renderer
            .stream()
            .unwrap()
            .published_cells(2)
            .unwrap()
            .contains(&unresolved)
        {
            break;
        }
        renderer
            .stream_step(&scene, focus, Vec3::X, 0.8, 8192)
            .unwrap();
    }
    let cells = renderer.stream().unwrap().published_cells(2).unwrap();
    assert!(!cells.contains(&unresolved), "L2 coverage never drained");
    assert_eq!(cells[cell], sdf_core::brickmap::EMPTY_SLOT);
    let after = renderer.measure_trace_work(&cam, &settings).unwrap();
    assert_eq!(renderer.read_depth_at(0, 0).unwrap(), None);
    assert!(
        after.level_dda_iterations < before.level_dda_iterations,
        "expected resolved-empty jumps to reduce DDA work, {before:?} -> {after:?}"
    );
}

fn assert_regional_fallback(independent: u32, shift: f64, sample_x: f64, radius: f64) {
    let ctx = context();
    let scene = Node::intersection([Node::sphere(radius), Node::plane(Vec3::Y, 0.0)]);
    let cfg = ClipmapConfig {
        levels: independent + 1,
        coverage: Coverage::RingRegions(independent),
        ..config()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(cfg, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut renderer =
        ClipmapRenderer::new_streaming(ctx.device(), ctx.queue(), &scene, plan, render_config(1.0))
            .unwrap();
    let focus = Vec3::X * shift;
    let first = renderer
        .stream_step(&scene, focus, Vec3::X, 0.8, 8192)
        .unwrap();
    let publication = first.published.unwrap();
    assert_eq!(
        publication.dirty_levels,
        (0..independent).collect::<Vec<_>>()
    );
    assert!(publication.baked_slots.is_empty());
    let camera_at = |x| Camera {
        eye: Vec3::new(x, 3.0, 2.0),
        target: Vec3::new(x, 0.0, 0.0),
        up: Vec3::Y,
        fov_y: 0.35,
    };
    let sample = |renderer: &ClipmapRenderer, x| {
        renderer
            .render(&camera_at(x), &settings(), DebugView::Level)
            .unwrap();
        let color = renderer.read_frame().unwrap().image.pixel(80, 60);
        let depth = renderer
            .read_depth_at(80, 60)
            .unwrap()
            .expect("visible surface");
        (color, depth)
    };
    let ([red, green, blue], fallback_depth) = sample(&renderer, sample_x);
    assert!(green > blue);
    if independent == 2 {
        assert!(green > red, "expected green L2 fallback");
    } else {
        assert_eq!(red, green, "expected yellow L3 fallback");
        // This ray hits outside L1 and enters through the L2 DDA itself.
        // Its unresolved cells must survive the empty-block optimization.
        let ([red, green, blue], _) = sample(&renderer, 44.0);
        assert!(
            red == green && green > blue,
            "expected L3 fallback from the L2 shell"
        );
    }

    let mut seen_levels = vec![false; independent as usize];
    let mut saw_fine = false;
    for _ in 0..240 {
        let step = renderer
            .stream_step(&scene, focus, Vec3::X, 0.8, 8192)
            .unwrap();
        if let Some(regions) = step.published.and_then(|p| p.regions) {
            seen_levels[regions.level as usize] = true;
            if regions.level == 0 && !saw_fine {
                assert!(seen_levels[1..].iter().all(|seen| *seen));
                let parent = renderer.stream().unwrap().published_cells(1).unwrap();
                assert!(parent.contains(&sdf_core::UNRESOLVED_SLOT));
                saw_fine = true;
            }
            let (color, depth) = sample(&renderer, sample_x);
            assert!((depth - fallback_depth).abs() < 0.02);
            if color[0] == color[1] && color[1] == color[2] {
                assert!(saw_fine);
                renderer.validate_stream().unwrap();
                return;
            }
        }
    }
    panic!("L0 did not take ownership of the sample");
}

#[test]
fn gpu_fixed_world_fallback_tracks_edits_and_yields_to_resolved_regions() {
    let ctx = context();
    let scene = Node::intersection([Node::sphere(44.0), Node::plane(Vec3::Y, 0.0)]);
    let cfg = ClipmapConfig {
        coverage: Coverage::RingRegions(2),
        ..config()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(cfg, Vec3::X * -48.0).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let fallback = *plan.clipmap.world_fallback().unwrap();
    let mut renderer =
        ClipmapRenderer::new_streaming(ctx.device(), ctx.queue(), &scene, plan, render_config(1.0))
            .unwrap();
    let focus = Vec3::X * 32.0;
    let camera = Camera {
        eye: Vec3::new(32.0, 15.0, 2.0),
        target: focus,
        up: Vec3::Y,
        fov_y: 0.35,
    };
    let sample = |renderer: &ClipmapRenderer| {
        renderer
            .render(&camera, &settings(), DebugView::Level)
            .unwrap();
        let color = renderer.read_frame().unwrap().image.pixel(80, 60);
        (color, renderer.read_depth_at(80, 60).unwrap().unwrap())
    };
    let (outside_color, original_depth) = sample(&renderer);
    let hits = renderer.trace_primary_hits(&camera, &settings()).unwrap();
    let centre_hit = hits[80 + settings().width * 60].expect("first teleported frame hits ground");
    assert_eq!(centre_hit.level, fallback.level());
    assert!(!renderer.stream().unwrap().has_pending_work());
    assert!(
        outside_color[1] > outside_color[0],
        "fixed map draws outside the moving stack"
    );
    let first = renderer
        .stream_step(&scene, focus, -Vec3::Y, 0.8, 8192)
        .unwrap();
    assert_eq!(first.published.unwrap().dirty_levels, vec![0, 1]);
    assert_eq!(sample(&renderer), (outside_color, original_depth));

    let list = sdf_core::EditList::from_node(&scene).unwrap();
    let mut edits = sdf_core::revision::EditSession::from_edit_list(list);
    edits.add(
        sdf_core::EditOp::Union,
        Node::translate(focus + Vec3::Y * 3.0, Node::sphere(4.0)),
    );
    let revision = edits.freeze();
    assert!(renderer.queue_revision(revision.clone()));
    let publication = (0..100)
        .find_map(|_| {
            let step = renderer
                .stream_step(&scene, focus, -Vec3::Y, 0.8, 8192)
                .unwrap();
            assert!(step.failed.is_none(), "{:?}", step.failed);
            if step.published.is_none() && step.baked == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            step.published
        })
        .expect("edit publication");
    assert!(publication.edited);
    assert!(publication.dirty_levels.contains(&2));
    assert_eq!(
        renderer.stream().unwrap().clipmap().world_fallback(),
        Some(&fallback)
    );
    let (edited_color, edited_depth) = sample(&renderer);
    assert!(
        edited_color[1] > edited_color[0],
        "edit appears on the fixed fallback"
    );
    assert!(edited_depth < original_depth - 3.0);

    for _ in 0..160 {
        let step = renderer
            .stream_step(&scene, focus, -Vec3::Y, 0.8, 8192)
            .unwrap();
        if step.published.is_none() {
            continue;
        }
        let (color, depth) = sample(&renderer);
        if color[0] == color[1] && color[1] == color[2] {
            assert!((depth - edited_depth).abs() < 0.5);
            renderer.validate_stream().unwrap();
            return;
        }
    }
    panic!("moving fine levels did not replace the edited fixed fallback");
}

#[test]
fn gpu_coincident_fixed_fallback_bricks_are_copied_not_rebaked() {
    // Large World's fixed fallback is planned on the coarsest moving level's
    // brick size whenever the scene fits at that size, so an edit dirties the
    // same world bricks twice. The fallback must copy the complete baked
    // payload byte for byte instead of evaluating the same fold again.
    let ctx = context();
    let scene = scene();
    let cfg = ClipmapConfig {
        coverage: Coverage::RingRegions(2),
        ..config()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(cfg, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let fallback = *plan.clipmap.world_fallback().expect("fixed fallback");
    let coarsest = *plan.clipmap.level(1).expect("coarsest moving level");
    assert_eq!(
        fallback.brick_size(),
        coarsest.brick_size(),
        "fixture needs a coincident fallback lattice"
    );
    let fallback_level = plan.clipmap.levels().len() as u32 - 1;
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        ClipmapRenderConfig {
            normals: sdf_gpu::ClipmapNormalSource::Atlas,
            ..render_config(1.0)
        },
    )
    .unwrap();
    renderer
        .stream_step(&scene, Vec3::ZERO, Vec3::Y, 0.8, 8192)
        .unwrap();
    let old_fallback_slots: std::collections::HashSet<u32> = renderer
        .stream()
        .unwrap()
        .published_cells(fallback_level as usize)
        .unwrap()
        .iter()
        .copied()
        .collect();

    let list = sdf_core::EditList::from_node(&scene).unwrap();
    let mut edits = sdf_core::revision::EditSession::from_edit_list(list);
    edits.add(
        sdf_core::EditOp::Union,
        Node::translate(Vec3::new(0.0, 3.0, 0.0), Node::sphere(1.0)),
    );
    let revision = edits.freeze();
    assert!(renderer.queue_revision(revision));

    let mut copied = 0usize;
    let mut published = false;
    for _ in 0..200 {
        let step = renderer
            .stream_step(&scene, Vec3::ZERO, Vec3::Y, 0.8, 8192)
            .unwrap();
        assert!(step.failed.is_none(), "{:?}", step.failed);
        copied += step
            .bake_levels
            .iter()
            .filter(|stats| stats.level == fallback_level)
            .map(|stats| stats.copied)
            .sum::<usize>();
        if step.published.is_some() {
            published = true;
            break;
        }
        if step.baked == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    assert!(published, "edit never published");
    if renderer.classify_mode() == sdf_gpu::ClassifyMode::Off {
        assert!(copied > 0, "the fixed fallback rebaked coincident bricks");
    } else {
        // The GPU path disables the coincident-lattice alias in v1 (§2.5) and
        // bakes those fallback cells redundantly instead.
        assert_eq!(copied, 0, "the GPU classifier path must not alias");
    }

    // Both levels use the same brick size and origin here, so a cell index names
    // the same world AABB in each. Only check new fallback slots to ensure
    // the comparison exercises the copy rather than the initial bake.
    let clipmap = renderer.stream().unwrap().clipmap();
    let fallback = clipmap.level(fallback_level).unwrap();
    let moving = clipmap.level(1).unwrap();
    assert_eq!(fallback.origin(), moving.origin());
    assert_eq!(fallback.brick_size(), moving.brick_size());
    let grid = moving.grid();
    let mut compared = 0usize;
    for z in 0..grid {
        for y in 0..grid {
            for x in 0..grid {
                let (Some(moving_slot), Some(fallback_slot)) = (
                    renderer.slot_of(1, (x, y, z)),
                    renderer.slot_of(fallback_level, (x, y, z)),
                ) else {
                    continue;
                };
                if old_fallback_slots.contains(&fallback_slot) {
                    continue;
                }
                assert_eq!(
                    renderer.read_meta(moving_slot).unwrap(),
                    renderer.read_meta(fallback_slot).unwrap(),
                    "metadata differs at ({x}, {y}, {z})"
                );
                let (moving_samples, moving_scale) = renderer.read_brick(moving_slot).unwrap();
                let (copied_samples, copied_scale) = renderer.read_brick(fallback_slot).unwrap();
                assert_eq!(
                    moving_scale, copied_scale,
                    "scale differs at ({x}, {y}, {z})"
                );
                assert_eq!(
                    moving_samples, copied_samples,
                    "copied samples differ from the moving brick at ({x}, {y}, {z})"
                );
                assert_eq!(
                    renderer.read_brick_normals(moving_slot).unwrap(),
                    renderer.read_brick_normals(fallback_slot).unwrap(),
                    "copied normals differ from the moving brick at ({x}, {y}, {z})"
                );
                compared += 1;
            }
        }
    }
    if renderer.classify_mode() == sdf_gpu::ClassifyMode::Off {
        assert_eq!(compared, copied, "every copied fallback brick has a source");
    }
}

#[test]
fn gpu_streaming_recenter_matches_a_fresh_stack_and_reuses_slots() {
    let ctx = context();
    let scene = scene();
    let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;
    let eye0 = Vec3::new(0.0, 5.0, 12.0);
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config(), eye0).expect("clipmap"),
        atlas_capacity(512),
    )
    .expect("plan");
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        render_config(step_scale),
    )
    .expect("streaming renderer");
    assert!(renderer.is_streaming());

    let eye1 = eye0 + Vec3::new(1.2, 0.0, 0.0);
    let cam1 = camera(eye1);
    let forward = (cam1.target - cam1.eye).normalize_or_zero();
    let mut published = None;
    let mut previous = None;
    let mut any_started = None;
    let mut total_baked = 0usize;
    for step in 0..500 {
        let update = renderer
            .stream_step(&scene, eye1, forward, cam1.fov_y, 512)
            .expect("stream step");
        if let Some(before) = previous {
            assert!(
                update.pending < before,
                "step {step} made no progress: {before} -> {} pending",
                update.pending
            );
        }
        if update.started.is_some() {
            any_started = update.started;
        }
        total_baked += update.baked;
        previous = Some(update.pending);
        if update.published.is_some() {
            published = Some(update);
            break;
        }
    }
    let update = published.expect("stream never published");
    let started = any_started.expect("no recenter started");
    assert!(total_baked > 0, "a recenter with no edge bricks");
    assert!(update.stream.reused > 0);
    assert!(update.stream.retired > 0 || started.level_moves > 0);

    assert_render_matches_fresh(
        &ctx,
        &renderer,
        &scene,
        &cam1,
        Clipmap::around(config(), eye1).expect("fresh clipmap"),
    );
}

#[test]
fn gpu_split_recenter_matches_a_fresh_stack_before_outer_catch_up() {
    let ctx = context();
    let scene = Node::intersection([Node::sphere(40.0), Node::plane(Vec3::Y, 0.0)]);
    let config = ClipmapConfig {
        levels: 4,
        ..config()
    };
    let eye0 = Vec3::new(0.0, 5.0, 9.0);
    let initial = Clipmap::around(config, eye0).expect("initial clipmap");
    let plan =
        ClipmapPlan::plan(&scene, initial.clone(), atlas_capacity(512)).expect("initial plan");
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        render_config(1.0 / scene.lipschitz().max(1.0) as f32),
    )
    .expect("streaming renderer");
    renderer.set_split_recenter(true);
    renderer.set_max_focus_step(3.0);
    renderer.set_stream_max_edge(160_000);

    // Look along the strip the old near cube leaves behind. Rays cross its
    // boundary at a range of depths as the outer shell takes over.
    let eye = eye0 + Vec3::new(2.6, 0.0, 0.0);
    let cam = Camera::new(
        eye,
        Vec3::new(-24.0, 0.0, 7.0),
        Vec3::Y,
        45.0_f64.to_radians(),
    );
    let forward = (cam.target - cam.eye).normalize_or_zero();
    let update = (0..128)
        .map(|_| {
            renderer
                .stream_step(&scene, eye, forward, cam.fov_y, 4096)
                .expect("stream step")
        })
        .find(|step| step.published.is_some())
        .expect("near update published");
    assert!(update.camera_pending);
    assert_eq!(update.published.unwrap().dirty_levels, [0, 1, 2]);
    renderer.validate_stream().expect("valid published slots");
    let mixed = renderer.stream().expect("stream").clipmap();
    let target = Clipmap::around(config, eye).expect("target clipmap");
    assert_eq!(&mixed.levels()[..2], &target.levels()[..2]);
    assert_eq!(&mixed.levels()[2..], &initial.levels()[2..]);
    assert_render_matches_fresh(&ctx, &renderer, &scene, &cam, mixed.clone());
}

#[test]
fn gpu_latest_camera_keeps_overlapping_bakes_and_publishes_the_new_target() {
    let ctx = context();
    if std::env::var("SDF_GPU_CLASSIFY").as_deref() == Ok("on") {
        // The CPU-path test asserts intermediate retarget pacing; the GPU
        // classifier can publish the whole band in one submission. The
        // classifier-specific recenter test covers the equivalent end state.
        return;
    }
    let scene = Node::intersection([Node::sphere(40.0), Node::plane(Vec3::Y, 0.0)]);
    let config = ClipmapConfig {
        levels: 3,
        ..config()
    };
    let initial = Clipmap::around(config, Vec3::ZERO).expect("initial clipmap");
    let plan =
        ClipmapPlan::plan(&scene, initial.clone(), atlas_capacity(512)).expect("initial plan");
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        render_config(1.0 / scene.lipschitz().max(1.0) as f32),
    )
    .expect("streaming renderer");
    renderer.set_latest_camera(true);
    renderer.set_max_focus_step(2.0);
    renderer.set_stream_max_edge(160_000);

    let cam = camera(Vec3::new(5.5, 5.0, 9.0));
    let first_eye = Vec3::X * 1.5;
    let first = (0..32)
        .map(|_| {
            renderer
                .stream_step(&scene, first_eye, Vec3::X, cam.fov_y, 512)
                .expect("initial stream step")
        })
        .find(|step| step.baked > 0 || step.published.is_some())
        .expect("some bakes submitted");
    if renderer.classify_mode() == sdf_gpu::ClassifyMode::Off {
        assert!(first.baked > 0 && first.published.is_none());
        assert_eq!(renderer.focus(), initial.focus());
    } else {
        // The GPU classifier can finish the whole band in the first step, so
        // there is no guaranteed intermediate published frame to observe.
        assert!(first.baked > 0 || first.published.is_some());
    }

    let eye = Vec3::X * 5.5;
    let publication = (0..128)
        .map(|_| {
            renderer
                .stream_step(&scene, eye, Vec3::X, cam.fov_y, 4096)
                .expect("retargeted stream step")
        })
        .find(|step| step.published.is_some())
        .expect("retarget published");
    if renderer.classify_mode() == sdf_gpu::ClassifyMode::Off {
        assert_eq!(publication.stream.camera_retargets, 1);
        assert!(publication.stream.camera_retained_bricks > 0);
    }
    assert!(renderer.focus().x > 2.0);
    renderer.validate_stream().expect("valid published slots");
    let lattice = renderer.stream().expect("stream").clipmap().clone();
    assert_render_matches_fresh(&ctx, &renderer, &scene, &cam, lattice);
}

#[test]
fn gpu_brick_update_colors_follow_publication_and_keep_prior_hues() {
    let ctx = context();
    if std::env::var("SDF_GPU_CLASSIFY").as_deref() == Ok("on") {
        // The colour test drives two CPU-paced publications; one classifier
        // submission can satisfy both, so its stepping assumptions do not hold.
        return;
    }
    let scene = Node::intersection([Node::sphere(40.0), Node::plane(Vec3::Y, 0.0)]);
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config(), Vec3::ZERO).expect("initial clipmap"),
        atlas_capacity(512),
    )
    .expect("initial plan");
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        render_config(1.0 / scene.lipschitz().max(1.0) as f32),
    )
    .expect("streaming renderer");
    // Look down across the old edge of L0 and the next two entering bands.
    let camera = Camera::new(
        Vec3::new(9.0, 4.0, 0.0),
        Vec3::new(9.0, 0.0, 0.0),
        Vec3::Z,
        45.0_f64.to_radians(),
    );
    let capture = |renderer: &ClipmapRenderer| {
        renderer
            .render(&camera, &settings(), DebugView::BrickUpdates)
            .expect("render brick updates");
        renderer.read_frame().expect("brick update image").image
    };
    let initial = capture(&renderer);
    assert!(
        initial
            .pixels
            .chunks_exact(3)
            .all(|rgb| rgb[0] == rgb[1] && rgb[1] == rgb[2])
    );
    let eye = Vec3::new(1.25, 0.0, 0.0);
    let pending = renderer
        .stream_step(&scene, eye, -Vec3::Y, camera.fov_y, 512)
        .expect("start recenter");
    if renderer.classify_mode() == sdf_gpu::ClassifyMode::Off {
        assert!(pending.pending > 0 && pending.published.is_none());
        assert_eq!(capture(&renderer).pixels, initial.pixels);
    } else {
        // One classifier submission can finish the recenter, so the previous
        // stack may already have been replaced.
        assert!(pending.baked > 0 || pending.published.is_some());
    }

    let mut publish = |eye| {
        let mut steps = 0;
        assert!((0..128).any(|_| {
            let step = renderer
                .stream_step(&scene, eye, -Vec3::Y, camera.fov_y, 4096)
                .expect("stream step");
            if steps < 6 {
                eprintln!(
                    "DEBUG publish step {steps}: pending {} detail_remaining {} baked {} published {} failed {:?}",
                    step.pending,
                    step.detail_remaining,
                    step.baked,
                    step.published.is_some(),
                    step.failed
                );
            }
            steps += 1;
            step.published.is_some()
        }));
        capture(&renderer)
    };
    let first = publish(eye);
    let second = publish(eye * 2.0);
    let blue = |rgb: &[u8]| rgb[2] > rgb[1] && rgb[1] > rgb[0];
    let green = |rgb: &[u8]| rgb[1] > rgb[0] && rgb[0] > rgb[2];
    assert!(first.pixels.chunks_exact(3).any(blue));
    assert!(second.pixels.chunks_exact(3).any(green));
    assert!(
        first
            .pixels
            .chunks_exact(3)
            .zip(second.pixels.chunks_exact(3))
            .any(|(before, after)| blue(before) && blue(after) && after[2] < before[2]),
        "retained bricks should keep the first hue at lower brightness"
    );
}

fn assert_render_matches_fresh(
    ctx: &GpuContext,
    renderer: &ClipmapRenderer,
    scene: &Node,
    camera: &Camera,
    lattice: Clipmap,
) {
    renderer
        .render(camera, &settings(), DebugView::Shaded)
        .expect("render streamed");
    let streamed = renderer.read_frame().expect("streamed frame");

    // A fresh stack on the published lattice is the reference. The stream must agree
    // on both hit coverage and depth.
    let fresh_plan = ClipmapPlan::plan(scene, lattice, atlas_capacity(512)).expect("fresh plan");
    let fresh_list = sdf_core::EditList::from_node(scene).expect("fresh list");
    let fresh_index = sdf_core::EditIndex::build(&fresh_list);
    let mut fresh = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &fresh_list,
        &fresh_index,
        fresh_plan,
        render_config(1.0 / scene.lipschitz().max(1.0) as f32),
    )
    .expect("fresh renderer");
    fresh.build().expect("fresh bake");
    fresh
        .render(camera, &settings(), DebugView::Shaded)
        .expect("render fresh");
    let reference = fresh.read_frame().expect("fresh frame");

    let mut shared = 0usize;
    let mut either = 0usize;
    for (a, b) in streamed.gbuffer.hit.iter().zip(&reference.gbuffer.hit) {
        if *a != 0 || *b != 0 {
            either += 1;
        }
        if *a != 0 && *b != 0 {
            shared += 1;
        }
    }
    assert!(shared > 0, "both renders missed the ground");
    let iou = shared as f64 / either as f64;
    assert!(iou > 0.999, "streamed/fresh hit IoU {iou}");

    let mut compared = 0usize;
    for ((a, b), (da, db)) in streamed
        .gbuffer
        .hit
        .iter()
        .zip(&reference.gbuffer.hit)
        .zip(streamed.gbuffer.depth.iter().zip(&reference.gbuffer.depth))
    {
        if *a != 0 && *b != 0 {
            let diff = (da - db).abs();
            assert!(diff < 0.05, "depth difference {diff} m");
            compared += 1;
        }
    }
    assert!(compared > 0);
}

/// The published stack is the fallback for a camera that outruns the edge bake:
/// it must still cover a camera roughly a kilometre from the built focus, with
/// the coarser levels standing in for the stale fine ones.
#[test]
fn gpu_published_stack_covers_a_camera_that_flew_away() {
    let ctx = context();
    let scene = scene();
    let tape: Tape = compile(&scene).expect("compile");
    let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;
    let width = 160u32;
    let height = 90u32;
    let settings = RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 512,
        epsilon: 1e-3,
        max_distance: 2200.0,
    };
    let start = Vec3::new(0.0, 5.0, 12.0);
    let far = Vec3::new(-950.0, 5.0, 850.0);
    let camera = Camera {
        eye: far,
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y: 45.0_f64.to_radians(),
    };

    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config(), start).expect("clipmap"),
        atlas_capacity(512),
    )
    .expect("plan");
    let renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        ClipmapRenderConfig {
            width,
            height,
            atlas_side: 512,
            step_scale,
            normals: sdf_gpu::ClipmapNormalSource::default(),
        },
    )
    .expect("streaming renderer");
    renderer
        .render(&camera, &settings, DebugView::Shaded)
        .expect("clipmap render");
    let clip = renderer.read_frame().expect("clipmap frame");

    let teacher = GpuTeacher::new(ctx.device(), ctx.queue(), &tape, width, height, step_scale)
        .expect("teacher");
    teacher
        .render(&camera, &settings, DebugView::Shaded)
        .expect("teacher render");
    let reference = teacher.read_gbuffer().expect("teacher frame");

    const BLOCK: usize = 8;
    let blocks_x = (width as usize).div_ceil(BLOCK);
    let blocks_y = (height as usize).div_ceil(BLOCK);
    let mut covered = 0usize;
    let mut holes = 0usize;
    let mut solid = 0usize;
    let mut shared = 0usize;
    let mut either = 0usize;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut t = 0usize;
            let mut c = 0usize;
            for y in by * BLOCK..((by + 1) * BLOCK).min(height as usize) {
                for x in bx * BLOCK..((bx + 1) * BLOCK).min(width as usize) {
                    let i = y * width as usize + x;
                    if reference.hit[i] == 1 {
                        t += 1;
                    }
                    if clip.gbuffer.hit[i] == 1 {
                        c += 1;
                    }
                }
            }
            if t > 0 {
                covered += 1;
                if c == 0 {
                    holes += 1;
                    if t * 4 >= BLOCK * BLOCK {
                        solid += 1;
                    }
                }
            }
        }
    }
    for (a, b) in clip.gbuffer.hit.iter().zip(&reference.hit) {
        if *a == 1 || *b == 1 {
            either += 1;
        }
        if *a == 1 && *b == 1 {
            shared += 1;
        }
    }
    assert!(covered > 0, "teacher saw no geometry");
    let hole_fraction = holes as f64 / covered as f64;
    let iou = shared as f64 / either as f64;
    assert!(solid == 0, "{solid} region-sized holes");
    assert!(
        hole_fraction <= 0.02,
        "hole blocks {hole_fraction:.3} > 0.02"
    );
    assert!(iou >= 0.97, "hit IoU {iou:.3} < 0.97");
}

#[test]
fn atlas_side_tracks_the_3d_texture_limit() {
    let mut limits = wgpu::Limits::default();
    assert_eq!(sdf_gpu::atlas_side_for_limits(&limits, 512), Some(512));
    limits.max_texture_dimension_3d = 300;
    assert_eq!(sdf_gpu::atlas_side_for_limits(&limits, 512), Some(296));
    limits.max_texture_dimension_3d = 7;
    assert_eq!(sdf_gpu::atlas_side_for_limits(&limits, 512), None);
}

#[test]
fn gpu_classifier_recenter_matches_a_fresh_stack() {
    let ctx = context();
    let scene = scene();
    let step_scale = 1.0 / scene.lipschitz().max(1.0) as f32;
    let eye0 = Vec3::new(0.0, 5.0, 12.0);
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config(), eye0).expect("clipmap"),
        atlas_capacity(512),
    )
    .expect("plan");
    let mut renderer = ClipmapRenderer::new_streaming(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        render_config(step_scale),
    )
    .expect("streaming renderer");
    renderer
        .set_classify_mode(sdf_gpu::ClassifyMode::On)
        .expect("enable GPU classifier");

    let eye1 = eye0 + Vec3::new(1.2, 0.0, 0.0);
    let cam1 = camera(eye1);
    let forward = (cam1.target - cam1.eye).normalize_or_zero();
    let budget = 8192;
    let initial_focus = renderer.focus();
    let first = renderer
        .stream_step_interactive(eye1, forward, cam1.fov_y, budget)
        .expect("submit the first camera batch");
    assert!(first.failed.is_none(), "{:?}", first.failed);
    assert!(first.published.is_none());
    assert_eq!(first.baked, 0);
    assert_eq!(renderer.focus(), initial_focus);
    let in_flight = first.pending - renderer.stream().unwrap().pending_bricks();
    assert!((1..=budget).contains(&in_flight));
    let mut last_submission = first.classifier_submitted;
    assert_eq!(last_submission.unwrap().candidates, in_flight);
    assert!(first.classifier_completed.is_none());
    assert!(renderer.classifier_batch_in_flight());

    let mut total_baked = 0usize;
    let mut published = None;
    for _ in 0..32 {
        // Model the GPU making progress between viewer frames.
        ctx.wait().expect("complete the submitted camera batch");
        let update = renderer
            .stream_step_interactive(eye1, forward, cam1.fov_y, budget)
            .expect("stream step");
        assert!(update.failed.is_none(), "{:?}", update.failed);
        assert!(update.baked <= budget);
        if let Some(submission) = last_submission {
            let completed = update
                .classifier_completed
                .expect("collect the submitted batch");
            assert_eq!(completed.submission.submitted_at, submission.submitted_at);
            assert!(completed.observed_at >= submission.submitted_at);
        }
        last_submission = update.classifier_submitted;
        assert_eq!(
            renderer.classifier_batch_in_flight(),
            last_submission.is_some()
        );
        total_baked += update.baked;
        if update.published.is_some() {
            published = Some(update);
            break;
        }
    }
    published.expect("classifier recenter never published");
    assert!(total_baked > 0, "a recenter with no edge bricks");
    renderer
        .validate_stream()
        .expect("classifier recenter produced a valid stream");
    assert_render_matches_fresh(
        &ctx,
        &renderer,
        &scene,
        &cam1,
        Clipmap::around(config(), eye1).expect("fresh clipmap"),
    );
}

#[test]
fn gpu_classifier_refills_after_a_regional_publication() {
    let ctx = context();
    let scene = scene();
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(1),
        ..config()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut renderer =
        ClipmapRenderer::new_streaming(ctx.device(), ctx.queue(), &scene, plan, render_config(1.0))
            .unwrap();
    renderer
        .set_classify_mode(sdf_gpu::ClassifyMode::On)
        .unwrap();
    let focus = Vec3::X * 4.0;
    let mut refilled = false;
    for _ in 0..120 {
        ctx.wait().unwrap();
        let step = renderer
            .stream_step_interactive(focus, Vec3::X, 0.8, 8192)
            .unwrap();
        assert!(step.failed.is_none(), "{:?}", step.failed);
        if step.published.as_ref().is_some_and(|p| p.regions.is_some())
            && step.classifier_submitted.is_some()
        {
            assert!(step.classifier_completed.is_some());
            assert!(renderer.classifier_batch_in_flight());
            refilled = true;
        }
        if !step.pending_work && !step.camera_pending {
            assert!(
                refilled,
                "the stream never published and refilled in one step"
            );
            renderer.validate_stream().unwrap();
            return;
        }
    }
    panic!("regional work did not drain");
}

#[test]
fn gpu_world_pages_submit_classification_after_the_trace() {
    let ctx = context();
    let scene = scene();
    let config = ClipmapConfig {
        coverage: Coverage::RingRegions(2),
        ..config()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(config, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut renderer =
        ClipmapRenderer::new_streaming(ctx.device(), ctx.queue(), &scene, plan, render_config(1.0))
            .unwrap();
    assert!(renderer.enable_world_pages());
    renderer
        .set_classify_mode(sdf_gpu::ClassifyMode::On)
        .unwrap();
    let eye = Vec3::new(5.0, 2.0, 1.0);
    let camera = camera(eye);
    let forward = (camera.target - eye).normalize();
    for _ in 0..32 {
        let step = renderer
            .stream_step_interactive(eye, forward, camera.fov_y, 8192)
            .unwrap();
        assert!(step.failed.is_none(), "{:?}", step.failed);
        assert!(step.classifier_submitted.is_none());
        assert!(!renderer.classifier_batch_in_flight());
        renderer
            .render(&camera, &settings(), DebugView::Shaded)
            .unwrap();
        if let Some(batch) = renderer.submit_background_streaming() {
            assert!(batch.candidates <= 4096);
            assert!(renderer.classifier_batch_in_flight());
            assert!(renderer.submit_background_streaming().is_none());
            ctx.wait().unwrap();
            let step = renderer
                .stream_step_interactive(eye, forward, camera.fov_y, 8192)
                .unwrap();
            assert!(step.classifier_completed.is_some());
            renderer.validate_stream().unwrap();
            return;
        }
        ctx.wait().unwrap();
    }
    panic!("regional classifier did not submit");
}

#[test]
fn gpu_deformation_bake_reads_back_sample_bounds() {
    let ctx = context();
    let base = Node::sphere(4.0);
    let focus = Vec3::new(0.0, 0.0, 4.0);
    let cfg = ClipmapConfig {
        base_extent: 16.0,
        levels: 2,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::Ring,
    };
    let plan = ClipmapPlan::plan(
        &base,
        Clipmap::around(cfg, focus).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let mut renderer =
        ClipmapRenderer::new_streaming(ctx.device(), ctx.queue(), &base, plan, render_config(1.0))
            .unwrap();
    let forward = Vec3::new(0.0, 0.0, -1.0);
    renderer
        .stream_step(&base, focus, forward, 0.8, 8192)
        .unwrap();
    assert_eq!(
        renderer.stream().unwrap().sample_bounds_count(),
        0,
        "an undeformed scene must not pay for sample-bound readbacks"
    );

    let list = sdf_core::EditList::from_node(&base).expect("flatten");
    let mut session = EditSession::from_edit_list(list);
    let warp = Warp::grab(focus, 1.5, Vec3::new(0.0, 0.0, 0.15)).unwrap();
    let state = session.deformation().appended(warp);
    assert!(session.set_deformation(state));
    let revision = session.freeze();
    assert!(renderer.queue_revision(revision));

    let mut published = false;
    let mut bounds_seen = false;
    for _ in 0..600 {
        let step = renderer
            .stream_step(&base, focus, forward, 0.8, 8192)
            .unwrap();
        assert!(step.failed.is_none(), "{:?}", step.failed);
        if step.published.is_some() {
            published = true;
        }
        if renderer.stream().unwrap().sample_bounds_count() > 0 {
            bounds_seen = true;
        }
        if published && bounds_seen {
            break;
        }
        ctx.wait().unwrap();
    }
    assert!(published, "the deformation edit did not publish");
    assert!(
        bounds_seen,
        "the deformation bake read back no sample bounds"
    );

    let stream = renderer.stream().unwrap();
    let slot = (0..100_000u32)
        .find(|&slot| stream.slot_sample_bounds(slot).is_some())
        .expect("a loaded sample-bound slot");
    let (lo, hi) = stream.slot_sample_bounds(slot).expect("sample bounds");
    let (raw_lo, raw_hi) = renderer
        .read_sample_bounds(slot)
        .expect("raw sample bounds");
    assert!((lo - (f64::from(raw_lo) - 1e-4)).abs() < 1e-6);
    assert!((hi - (f64::from(raw_hi) + 1e-4)).abs() < 1e-6);
}
