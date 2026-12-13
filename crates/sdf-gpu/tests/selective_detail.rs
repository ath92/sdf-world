use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::{Camera, EditIndex, EditList, Node, RenderSettings, Tape, Vec3, compile};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, GpuTeacher};

#[test]
fn gpu_fence_survives_coarse_levels_csg_cuts_and_stream_publications() {
    let ctx = GpuContext::new().unwrap();
    let rail = Node::translate(
        Vec3::new(0.0, 1.07, 0.07),
        Node::cuboid(Vec3::new(3.0, 0.04, 0.04)),
    );
    let bounds = rail.aabb();
    let scene = Node::difference(
        rail,
        Node::translate(
            Vec3::new(0.0, 1.07, 0.07),
            Node::cuboid(Vec3::new(0.35, 0.3, 0.3)),
        ),
    );
    let eye = Vec3::new(0.0, 1.07, 25.0);
    let camera = Camera::new(
        eye,
        Vec3::new(0.0, 1.07, 0.0),
        Vec3::Y,
        20.0_f64.to_radians(),
    );
    let settings = RenderSettings {
        width: 384,
        height: 216,
        max_steps: 256,
        epsilon: 0.001,
        max_distance: 60.0,
    };
    let config = ClipmapRenderConfig {
        width: 384,
        height: 216,
        atlas_side: 512,
        step_scale: 1.0,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    };
    let shape = ClipmapConfig {
        levels: 4,
        coverage: Coverage::Ring,
        ..Default::default()
    };
    let plan = || {
        ClipmapPlan::plan(
            &scene,
            Clipmap::around(shape, eye).unwrap(),
            atlas_capacity(512),
        )
        .unwrap()
    };
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let mut baseline =
        ClipmapRenderer::new(ctx.device(), ctx.queue(), &list, &index, plan(), config).unwrap();
    baseline.build().unwrap();
    baseline
        .render(&camera, &settings, DebugView::Shaded)
        .unwrap();
    let old = baseline.read_frame().unwrap();
    drop(baseline);
    let tape: Tape = compile(&scene).unwrap();
    let teacher = GpuTeacher::new(ctx.device(), ctx.queue(), &tape, 384, 216, 1.0).unwrap();
    teacher
        .render(&camera, &settings, DebugView::Shaded)
        .unwrap();
    let truth = teacher.read_gbuffer().unwrap();
    let mut renderer = ClipmapRenderer::new_refined(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan(),
        config,
        &[bounds],
        true,
    )
    .unwrap();
    renderer
        .render(&camera, &settings, DebugView::Shaded)
        .unwrap();
    let before = renderer.read_frame().unwrap();
    let count = |hits: &[u8]| hits.iter().filter(|&&h| h != 0).count();
    let reference = count(&truth.hit);
    let old_count = count(&old.gbuffer.hit);
    let fine = count(&before.gbuffer.hit);
    eprintln!("teacher {reference}, coarse {old_count}, refined {fine}");
    assert!(reference > 100);
    assert!(
        fine > old_count * 2,
        "selective detail must recover the missing fence"
    );
    let shared = truth
        .hit
        .iter()
        .zip(&before.gbuffer.hit)
        .filter(|(a, b)| **a != 0 && **b != 0)
        .count();
    assert!(shared as f64 / reference as f64 > 0.85);
    // Center cut stays empty: detail bakes the full CSG, not the tagged rail.
    for y in 106..110 {
        for x in 188..196 {
            assert_eq!(before.gbuffer.hit[y * 384 + x], 0);
        }
    }
    let mut publications = 0;
    for focus in [Vec3::new(1.0, 1.07, 24.0), Vec3::new(-1.0, 1.07, 26.0), eye] {
        for _ in 0..100 {
            let step = renderer
                .stream_step(&scene, focus, Vec3::new(0.0, 0.0, -1.0), camera.fov_y, 8192)
                .unwrap();
            if step.published.is_some() {
                publications += 1;
            }
            renderer
                .render(&camera, &settings, DebugView::Shaded)
                .unwrap();
            let frame = renderer.read_frame().unwrap();
            assert_eq!(
                frame.gbuffer.hit, before.gbuffer.hit,
                "fixed camera must not change at a publication"
            );
            for (i, &hit) in frame.gbuffer.hit.iter().enumerate() {
                if hit != 0 {
                    assert!((frame.gbuffer.depth[i] - before.gbuffer.depth[i]).abs() < 0.001);
                    for axis in 0..3 {
                        assert!(
                            (frame.gbuffer.normal[i][axis] - before.gbuffer.normal[i][axis]).abs()
                                < 0.001
                        );
                    }
                }
            }
            if step.pending == 0 && step.focus_lag < 0.3 {
                break;
            }
        }
    }
    assert!(publications >= 3);
    // One allocator spans the levels and the fine patches: the stream owns the
    // whole pool and the fine slots are a live prefix inside it.
    assert_eq!(
        renderer.stream().unwrap().atlas_capacity(),
        config.atlas_capacity()
    );
}

#[test]
fn gpu_an_eye_outside_the_fine_cube_hits_the_near_coarse_occluder_first() {
    let ctx = GpuContext::new().unwrap();
    let scene = Node::union([
        Node::sphere(2.0),
        Node::translate(
            Vec3::new(0.0, 0.0, 18.0),
            Node::cuboid(Vec3::new(3.0, 3.0, 1.0)),
        ),
    ]);
    let shape = ClipmapConfig {
        levels: 4,
        coverage: Coverage::Ring,
        ..Default::default()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(shape, Vec3::ZERO).unwrap(),
        atlas_capacity(512),
    )
    .unwrap();
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let config = ClipmapRenderConfig {
        width: 32,
        height: 32,
        ..Default::default()
    };
    let mut renderer =
        ClipmapRenderer::new(ctx.device(), ctx.queue(), &list, &index, plan, config).unwrap();
    renderer.build().unwrap();
    let camera = Camera::new(
        Vec3::new(0.0, 0.0, 30.0),
        Vec3::ZERO,
        Vec3::Y,
        30.0_f64.to_radians(),
    );
    let settings = RenderSettings {
        width: 32,
        height: 32,
        max_steps: 256,
        epsilon: 0.001,
        max_distance: 60.0,
    };
    renderer
        .render(&camera, &settings, DebugView::Shaded)
        .unwrap();
    let frame = renderer.read_frame().unwrap();
    let centre = 16 * 32 + 16;
    assert_eq!(frame.gbuffer.hit[centre], 1);
    assert!(
        (frame.gbuffer.depth[centre] - 11.0).abs() < 0.1,
        "near box must occlude distant fine sphere"
    );
}

#[test]
fn gpu_residency_view_distinguishes_pinned_and_moving_bricks_at_the_same_resolution() {
    let ctx = GpuContext::new().unwrap();
    let left = Node::translate(-Vec3::X, Node::cuboid(Vec3::splat(0.45)));
    let right = Node::translate(Vec3::X, Node::cuboid(Vec3::splat(0.45)));
    let bounds = left.aabb();
    let scene = Node::union([left, right]);
    let camera = Camera::new(
        Vec3::new(0.0, 0.0, 6.0),
        Vec3::ZERO,
        Vec3::Y,
        40_f64.to_radians(),
    );
    let settings = RenderSettings {
        width: 128,
        height: 64,
        max_steps: 128,
        epsilon: 0.001,
        max_distance: 30.0,
    };
    let config = ClipmapRenderConfig {
        width: 128,
        height: 64,
        atlas_side: 320,
        ..Default::default()
    };
    let coverage = ClipmapConfig {
        levels: 2,
        coverage: Coverage::Ring,
        ..Default::default()
    };
    let plan = ClipmapPlan::plan(
        &scene,
        Clipmap::around(coverage, Vec3::ZERO).unwrap(),
        config.atlas_capacity(),
    )
    .unwrap();
    let renderer = ClipmapRenderer::new_refined(
        ctx.device(),
        ctx.queue(),
        &scene,
        plan,
        config,
        &[bounds],
        true,
    )
    .unwrap();
    renderer
        .render(&camera, &settings, DebugView::BrickResidency)
        .unwrap();
    let frame = renderer.read_frame().unwrap();
    let [rp, gp, bp] = frame.image.pixel(48, 32);
    let [rs, gs, bs] = frame.image.pixel(80, 32);
    assert!(gp > rp && bp > rp, "pinned surface should render in teal");
    assert!(
        rs > gs && gs > bs,
        "streamed surface should render in amber"
    );
    assert_eq!(frame.image.pixel(64, 32), [0, 0, 0]);
}
