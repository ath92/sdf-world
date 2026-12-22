//! GPU clipmap: bake values against the teacher, and multi-level compositing.
//!
//! These tests run the real WGSL bake and traversal. They are the Phase 6
//! acceptance in miniature: the atlas samples are checked against the CPU f64
//! oracle at the same brick coordinates (PLAN §9.5), and the render is checked
//! for far-field hits that only the coarse levels can provide.

use sdf_core::bake::fold_active;
use sdf_core::brickmap::BRICK_GRID;
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::material::MaterialShape;
use sdf_core::{
    Aabb, Camera, EditIndex, EditList, MaterialRegion, Node, Preset, RenderSettings, Vec3,
};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, SphereActor};

fn context() -> GpuContext {
    GpuContext::new().expect("GPU context")
}

fn settings(width: u32, height: u32) -> RenderSettings {
    RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 0.002,
        max_distance: 400.0,
    }
}

/// A compact CSG scene: smooth union of a sphere and a box, minus a sphere.
fn compact_scene() -> Node {
    let blob = Node::smooth_union(
        Node::sphere(0.9),
        Node::translate(Vec3::new(0.6, 0.1, -0.2), Node::cuboid(Vec3::splat(0.4))),
        0.15,
    );
    Node::difference(
        blob,
        Node::translate(Vec3::new(0.0, -0.8, 0.0), Node::sphere(0.3)),
    )
}

fn clipmap_config(levels: u32, coverage: Coverage, base_extent: f64) -> ClipmapConfig {
    ClipmapConfig {
        base_extent,
        levels,
        coverage,
        ..ClipmapConfig::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_renderer(
    ctx: &GpuContext,
    list: &EditList,
    index: &EditIndex,
    scene: &Node,
    coverage: Coverage,
    levels: u32,
    base_extent: f64,
    focus: Vec3,
    width: u32,
    height: u32,
) -> ClipmapRenderer {
    let clipmap =
        Clipmap::around(clipmap_config(levels, coverage, base_extent), focus).expect("clipmap");
    let plan = ClipmapPlan::plan(scene, clipmap, atlas_capacity(512)).expect("clipmap plan");
    let config = ClipmapRenderConfig {
        width,
        height,
        atlas_side: 512,
        step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    };
    let mut renderer = ClipmapRenderer::new(ctx.device(), ctx.queue(), list, index, plan, config)
        .expect("clipmap renderer");
    renderer.build().expect("clipmap bake");
    renderer
}

#[test]
fn gpu_axis_aligned_rays_on_brick_faces_hit_the_sphere() {
    let ctx = context();
    let scene = Node::sphere(1.0);
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    // Odd resolution puts both centerlines directly on the x=0 and y=0
    // brick faces of the centered clipmap.
    let size = 65;
    let renderer = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        1,
        16.0,
        Vec3::ZERO,
        size,
        size,
    );
    let camera = Camera::new(Vec3::Z * 4.0, Vec3::ZERO, Vec3::Y, 0.6);
    renderer
        .render(&camera, &settings(size, size), DebugView::Shaded)
        .unwrap();
    let frame = renderer.read_frame().unwrap();
    let middle = (size / 2) as usize;
    for i in middle - 15..=middle + 15 {
        for (x, y) in [(middle, i), (i, middle)] {
            let index = y * size as usize + x;
            assert_eq!(frame.gbuffer.hit[index], 1, "missing surface at ({x}, {y})");
        }
    }
}

#[test]
fn gpu_independent_sphere_actors_share_terrain_depth() {
    let ctx = context();
    // Keep the axis-aligned test ray off the terrain brick boundaries.
    let center = Vec3::new(0.11, 0.17, 0.0);
    let scene = Node::translate(center, Node::sphere(1.0));
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let size = 65;
    let renderer = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        1,
        16.0,
        Vec3::ZERO,
        size,
        size,
    );
    let settings = settings(size, size);
    let camera = Camera::new(center + Vec3::Z * 6.0, center, Vec3::Y, 0.6);
    let depth = |camera: &Camera, actors: &[SphereActor]| {
        renderer
            .render_presentation_with_actors(
                camera,
                &settings,
                DebugView::Normal,
                (size, size),
                actors,
                None,
            )
            .unwrap();
        (
            renderer
                .read_depth_at(32, 32)
                .unwrap()
                .unwrap_or_else(|| panic!("missing center hit for {camera:?} with {actors:?}")),
            renderer.read_frame().unwrap().image.pixel(32, 32),
        )
    };
    let terrain = depth(&camera, &[]);
    assert!((terrain.0 - 5.0).abs() < 0.03);
    let behind = SphereActor {
        center: center - Vec3::Z * 2.0,
        radius: 0.5,
    };
    let front = SphereActor {
        center: center + Vec3::Z * 3.0,
        radius: 0.5,
    };
    assert_eq!(depth(&camera, &[behind]), terrain);
    let front_hit = depth(&camera, &[behind, front]);
    assert!((front_hit.0 - 2.5).abs() < 0.001);
    assert!(
        front_hit.1[2] > front_hit.1[0],
        "front normal points toward the camera"
    );
    let inside = Camera::new(front.center, center, Vec3::Y, 0.6);
    let exit = depth(&inside, &[front]);
    assert!((exit.0 - 0.5).abs() < 0.001);
    assert!(
        exit.1[2] < exit.1[0],
        "exit normal points away from the camera"
    );
    assert_eq!(depth(&camera, &[behind]), terrain);
}

#[test]
fn gpu_actor_field_smooth_unions_into_terrain() {
    let ctx = context();
    // A terrain sphere and an actor sphere whose surfaces meet at the top.
    let center = Vec3::new(0.11, 0.17, 0.0);
    let scene = Node::translate(center, Node::sphere(1.0));
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let size = 65;
    let renderer = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        1,
        16.0,
        Vec3::ZERO,
        size,
        size,
    );
    let settings = settings(size, size);
    // A horizontal ray passes 5 cm above both surfaces. The hard union misses
    // the gap; the smooth union must fill it.
    let camera_at_height = |height| {
        Camera::new(
            center + Vec3::new(-5.0, height, 0.0),
            center + Vec3::new(5.0, height, 0.0),
            Vec3::Y,
            0.6,
        )
    };
    let camera = camera_at_height(1.05);
    let depth = |actors: &[SphereActor]| {
        renderer
            .render_presentation_with_actors(
                &camera,
                &settings,
                DebugView::Normal,
                (size, size),
                actors,
                None,
            )
            .unwrap();
        renderer.read_depth_at(32, 32).unwrap()
    };
    let hard = depth(&[]);
    assert!(
        hard.is_none(),
        "the hard union should miss the gap: {hard:?}"
    );
    let actor = SphereActor {
        center: center + Vec3::Y * 2.0,
        radius: 1.0,
    };
    let blended = depth(&[actor]).expect("the smooth union should fill the gap");
    assert!(
        (4.0..5.0).contains(&blended),
        "unexpected blend surface at {blended}"
    );

    renderer
        .set_materials(&[MaterialRegion::from_rgb(
            Aabb::new(center - Vec3::splat(3.0), center + Vec3::splat(3.0)),
            0x0000ff,
        )])
        .unwrap();
    let colour_at_height = |height| {
        renderer
            .render_presentation_with_actors(
                &camera_at_height(height),
                &settings,
                DebugView::Shaded,
                (size, size),
                &[actor],
                None,
            )
            .unwrap();
        renderer.read_frame().unwrap().image.pixel(32, 32)
    };
    let terrain = colour_at_height(0.05);
    let seam = colour_at_height(1.05);
    let ball = colour_at_height(2.05);
    assert!(terrain[0] == 0 && terrain[2] > 0, "{terrain:?}");
    assert!(ball[0] > ball[1] && ball[1] > ball[2], "{ball:?}");
    assert!(seam[0] > terrain[0] && seam[2] > ball[2], "{seam:?}");
}

#[test]
fn gpu_clipmap_samples_world_space_colour_with_a_padded_atlas() {
    let ctx = context();
    let focus = Vec3::new(24.0, -3.0, 12.0);
    let radius = 0.9;
    let scene = Node::translate(
        focus,
        Node::intersection([Node::sphere(radius), Node::plane(Vec3::Z, 0.0)]),
    );
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let clipmap = Clipmap::around(clipmap_config(1, Coverage::Ring, 8.0), focus).unwrap();
    // R8 rows in a 384-wide texture need a 512-byte staging pitch.
    let atlas_side = 384;
    let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(atlas_side)).unwrap();
    let mut renderer = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &list,
        &index,
        plan,
        ClipmapRenderConfig {
            width: 64,
            height: 48,
            atlas_side,
            step_scale: 1.0,
            normals: Default::default(),
        },
    )
    .unwrap();
    renderer.build().unwrap();
    renderer
        .set_materials(&[MaterialRegion::shell(
            focus,
            Vec3::splat(radius),
            MaterialShape::Sphere,
            radius,
            [
                0xff0000, 0xff0000, 0xff0000, 0xff0000, 0xff0000, 0x0000ff, 0x0000ff, 0x0000ff,
            ],
        )])
        .unwrap();
    let camera = Camera {
        eye: focus + Vec3::Z * 3.0,
        target: focus,
        ..Camera::default()
    };
    renderer
        .render(&camera, &settings(64, 48), DebugView::Shaded)
        .unwrap();
    let frame = renderer.read_frame().unwrap();
    for x in [32, 46] {
        assert_eq!(frame.gbuffer.hit[frame.gbuffer.index(x, 24)], 1);
    }
    let [red, green, blue] = frame.image.pixel(32, 24);
    assert!(blue > 100);
    assert_eq!([red, green], [0, 0]);
    let [red, green, blue] = frame.image.pixel(46, 24);
    assert!(red > 100);
    assert_eq!([green, blue], [0, 0]);
}

#[test]
fn gpu_baked_atlas_matches_the_teacher_at_brick_samples() {
    let ctx = context();
    let scene = compact_scene();
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let all_edits: Vec<u32> = (0..list.edits().len() as u32).collect();
    let renderer = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::FullNested,
        2,
        4.0,
        Vec3::ZERO,
        64,
        48,
    );

    let mut checked = 0usize;
    let mut surface_bricks = 0usize;
    let mut bounds_checked = 0usize;

    // Walk every planned brick of level 0 and level 1 by cell.
    for level in 0..2u32 {
        assert_eq!(renderer.stats().levels, 2);
        assert!(renderer.level_slots()[level as usize] > 0);
        let grid = BRICK_GRID;
        let mut level_checked = 0usize;
        let mut level_bounds_checked = 0usize;
        for z in 0..grid {
            for y in 0..grid {
                for x in 0..grid {
                    let Some(slot) = renderer.slot_of(level, (x, y, z)) else {
                        continue;
                    };
                    // Deterministic subset: one brick in four.
                    if (x + y + z) % 4 != 0 {
                        continue;
                    }
                    let (samples, scale) = renderer.read_brick(slot).expect("brick readback");
                    let meta = renderer.read_meta(slot).expect("meta readback");
                    if meta.2 & 1 != 0 {
                        surface_bricks += 1;
                    }
                    let step = f64::from(scale) / 255.0;
                    let mut teacher_min = f64::INFINITY;
                    let mut teacher_max = f64::NEG_INFINITY;
                    for k in 0..8u32 {
                        for j in 0..8u32 {
                            for i in 0..8u32 {
                                let p = renderer
                                    .sample_position(level, (x, y, z), (i, j, k))
                                    .expect("sample position");
                                let teacher = fold_active(&list, &all_edits, p);
                                teacher_min = teacher_min.min(teacher);
                                teacher_max = teacher_max.max(teacher);
                                let q = samples[(k * 64 + j * 8 + i) as usize];
                                let decoded = (f64::from(q) / 255.0 - 0.5) * f64::from(scale);
                                if teacher.abs() <= f64::from(scale) * 0.5 {
                                    assert!(
                                        (decoded - teacher).abs() <= 0.5 * step + 1e-4,
                                        "level {level} brick {x},{y},{z} sample {i},{j},{k}: \
                                         decoded {decoded} vs teacher {teacher}, step {step}",
                                    );
                                } else if teacher < 0.0 {
                                    assert_eq!(q, 0, "negative saturation at {p:?}");
                                } else {
                                    assert_eq!(q, 255, "positive saturation at {p:?}");
                                }
                                checked += 1;
                            }
                        }
                    }
                    if level_bounds_checked < 1 {
                        let (sample_min, sample_max) = renderer
                            .read_sample_bounds(slot)
                            .expect("sample extrema readback");
                        assert!(sample_min <= sample_max);
                        assert!(
                            (f64::from(sample_min) - teacher_min).abs() <= 0.5 * step + 1e-4,
                            "level {level} brick {x},{y},{z}: sample min {sample_min} \
                             vs teacher {teacher_min}, step {step}",
                        );
                        assert!(
                            (f64::from(sample_max) - teacher_max).abs() <= 0.5 * step + 1e-4,
                            "level {level} brick {x},{y},{z}: sample max {sample_max} \
                             vs teacher {teacher_max}, step {step}",
                        );
                        bounds_checked += 1;
                        level_bounds_checked += 1;
                    }
                    level_checked += 1;
                }
            }
        }
        assert!(level_checked > 0, "level {level} has no sampled brick");
    }
    assert!(checked > 5_000, "only {checked} samples checked");
    assert!(surface_bricks > 0, "no surface brick was sampled");
    assert!(bounds_checked > 0, "no brick sample extrema were checked");
}

#[test]
fn gpu_clip_bake_uses_the_sparse_asset_level_for_its_world_spacing() {
    let ctx = context();
    let field = sdf_core::examples::mesh_csg::thin_sparse(0..3).unwrap();
    let scene = Node::Primitive(sdf_core::Primitive::SampledField(field));
    let list = EditList::new(scene.clone());
    let index = EditIndex::build(&list);
    // h = 40/448 at L0 and doubles at L1. The finest asset spacing is
    // 0.0625 and the next is 0.125, so the two bakes use different grids.
    let renderer = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::FullNested,
        2,
        40.0,
        Vec3::ZERO,
        64,
        48,
    );
    let mut coarse_differences = 0;
    for level in 0..2 {
        let spacing = 40.0 * f64::from(1u32 << level) / f64::from(BRICK_GRID * 7);
        let mut checked = 0;
        for z in 28..36 {
            for y in 28..36 {
                for x in 28..36 {
                    let Some(slot) = renderer.slot_of(level, (x, y, z)) else {
                        continue;
                    };
                    let (samples, scale) = renderer.read_brick(slot).unwrap();
                    let half = f64::from(scale) * 0.5;
                    for k in 0..8 {
                        for j in 0..8 {
                            for i in 0..8 {
                                let point = renderer
                                    .sample_position(level, (x, y, z), (i, j, k))
                                    .unwrap();
                                let expected =
                                    field.eval_for_spacing(point, spacing).clamp(-half, half);
                                let decoded = (f64::from(samples[(k * 64 + j * 8 + i) as usize])
                                    / 255.0
                                    - 0.5)
                                    * f64::from(scale);
                                let tolerance = f64::from(scale) / 510.0 + 1e-4;
                                assert!(
                                    (decoded - expected).abs() <= tolerance,
                                    "{point:?} L{level}: {decoded} vs {expected}"
                                );
                                if level == 1
                                    && (expected - field.eval(point).clamp(-half, half)).abs()
                                        > 0.02
                                {
                                    coarse_differences += 1;
                                }
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 0, "L{level} had no sampled bricks");
    }
    assert!(coarse_differences > 10);
}

#[test]
fn gpu_ring_and_full_nested_render_the_same_surface() {
    let ctx = context();
    let scene = compact_scene();
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    // The eye starts outside level 0 and inside level 1, which is exactly the
    // case ring clipping has to get right.
    let camera = Camera {
        eye: Vec3::new(1.6, 1.2, 2.2),
        target: Vec3::new(0.0, 0.0, 0.0),
        ..Camera::default()
    };
    let settings = settings(160, 120);

    let full = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::FullNested,
        2,
        4.0,
        Vec3::ZERO,
        160,
        120,
    );
    full.render(&camera, &settings, DebugView::Shaded)
        .expect("full render");
    let full_frame = full.read_frame().expect("full readback");

    let ring = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        2,
        4.0,
        Vec3::ZERO,
        160,
        120,
    );
    ring.render(&camera, &settings, DebugView::Shaded)
        .expect("ring render");
    let ring_frame = ring.read_frame().expect("ring readback");

    let mut either = 0usize;
    let mut agree = 0usize;
    let mut depth_mismatch = 0usize;
    for index in 0..full_frame.gbuffer.pixel_count() {
        let a = full_frame.gbuffer.hit[index] == 1;
        let b = ring_frame.gbuffer.hit[index] == 1;
        if a || b {
            either += 1;
        }
        if a == b {
            agree += 1;
            if a {
                let da = full_frame.gbuffer.depth[index];
                let db = ring_frame.gbuffer.depth[index];
                if (da - db).abs() > 0.05 {
                    depth_mismatch += 1;
                }
            }
        }
    }
    assert!(either > 1000, "scene should cover a meaningful area");
    let iou = agree as f64 / either as f64;
    assert!(iou > 0.99, "ring/full hit masks disagree at IoU {iou}");
    assert_eq!(
        depth_mismatch, 0,
        "ring and full nested render different depths on the same surface"
    );
}

#[test]
fn gpu_regional_clipmap_can_skip_the_finest_level() {
    let ctx = context();
    let scene = compact_scene();
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let camera = Camera {
        eye: Vec3::new(0.11, 0.17, 3.0),
        target: Vec3::new(0.11, 0.17, 0.0),
        ..Camera::default()
    };
    let size = 65;
    let settings = settings(size, size);
    let mut renderer = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::RingRegions(1),
        2,
        4.0,
        Vec3::ZERO,
        size,
        size,
    );
    renderer
        .render(&camera, &settings, DebugView::Level)
        .unwrap();
    let fine = renderer.read_frame().unwrap();
    renderer.set_skip_finest_level(true);
    renderer
        .render(&camera, &settings, DebugView::Level)
        .unwrap();
    let coarse = renderer.read_frame().unwrap();
    let centre = (size * size / 2) as usize;
    assert_eq!(fine.gbuffer.hit[centre], 1);
    assert_eq!(
        coarse.gbuffer.hit[centre], 1,
        "parent must cover the skipped fine cube"
    );
    assert!((fine.gbuffer.depth[centre] - coarse.gbuffer.depth[centre]).abs() < 0.02);
    let rgb = centre * 3..centre * 3 + 3;
    assert_ne!(
        fine.image.pixels[rgb.clone()],
        coarse.image.pixels[rgb.clone()]
    );
    renderer.set_skip_finest_level(false);
    renderer
        .render(&camera, &settings, DebugView::Level)
        .unwrap();
    let restored = renderer.read_frame().unwrap();
    assert_eq!(fine.image.pixels[rgb.clone()], restored.image.pixels[rgb]);
}

#[test]
fn gpu_deferred_fine_levels_have_parent_coverage() {
    let ctx = context();
    let scene = compact_scene();
    let list = EditList::from_node(&scene).unwrap();
    let index = EditIndex::build(&list);
    let config = clipmap_config(3, Coverage::RingRegions(2), 4.0);
    let clipmap = Clipmap::new(config).unwrap();
    let plan =
        ClipmapPlan::plan_with_deferred_levels(&scene, clipmap, atlas_capacity(256), 2).unwrap();
    let size = 65;
    let settings = settings(size, size);
    let mut renderer = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &list,
        &index,
        plan,
        ClipmapRenderConfig {
            width: size,
            height: size,
            atlas_side: 256,
            step_scale: 1.0,
            normals: sdf_gpu::ClipmapNormalSource::default(),
        },
    )
    .unwrap();
    renderer.build().unwrap();
    let camera = Camera {
        eye: Vec3::new(0.11, 0.17, 3.0),
        target: Vec3::new(0.11, 0.17, 0.0),
        ..Camera::default()
    };
    renderer
        .render(&camera, &settings, DebugView::Level)
        .unwrap();
    let fallback = renderer.read_frame().unwrap();
    renderer.set_skip_finest_levels(2);
    renderer
        .render(&camera, &settings, DebugView::Level)
        .unwrap();
    let skipped = renderer.read_frame().unwrap();
    let centre = (size * size / 2) as usize;
    assert_eq!(fallback.gbuffer.hit[centre], 1);
    assert_eq!(skipped.gbuffer.hit[centre], 1);
    assert!((fallback.gbuffer.depth[centre] - skipped.gbuffer.depth[centre]).abs() < 0.02);
}

#[test]
fn gpu_coarse_levels_render_geometry_beyond_the_fine_cube() {
    let ctx = context();
    let ground = Node::translate(
        Vec3::new(0.0, -1.0, 0.0),
        Node::cuboid(Vec3::new(200.0, 1.0, 200.0)),
    );
    let scene = Node::union([
        ground,
        Node::translate(Vec3::new(0.0, 1.0, -6.0), Node::sphere(1.0)),
    ]);
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let eye = Vec3::new(0.0, 3.0, 0.0);
    // Look down gently so the ground crossing lands around 100 m, deep in the
    // coarse levels rather than in the fine level under the camera.
    let camera = Camera {
        eye,
        target: Vec3::new(0.0, 0.0, -100.0),
        ..Camera::default()
    };
    let settings = settings(160, 120);

    let single = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        1,
        32.0,
        eye,
        160,
        120,
    );
    single
        .render(&camera, &settings, DebugView::Shaded)
        .expect("single-level render");
    let single_frame = single.read_frame().expect("single readback");
    let single_hits: usize = single_frame
        .gbuffer
        .hit
        .iter()
        .map(|&h| usize::from(h))
        .sum();

    let stack = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        4,
        32.0,
        eye,
        160,
        120,
    );
    stack
        .render(&camera, &settings, DebugView::Shaded)
        .expect("clipmap render");
    let frame = stack.read_frame().expect("clipmap readback");
    let hits: usize = frame.gbuffer.hit.iter().map(|&h| usize::from(h)).sum();
    // The single level can only reach ~22 m (its cube's far corners); the stack
    // must put real geometry past that.
    let far_hits = frame
        .gbuffer
        .depth
        .iter()
        .filter(|depth| **depth > 32.0)
        .count();
    let single_far = single_frame
        .gbuffer
        .depth
        .iter()
        .filter(|depth| **depth > 32.0)
        .count();
    assert!(
        far_hits > 500 && single_far == 0,
        "stack far hits {far_hits} (single {single_far}); total {hits} vs {single_hits}"
    );

    // The level debug view must show more than one level doing work.
    stack
        .render(&camera, &settings, DebugView::Level)
        .expect("level view");
    let level_frame = stack.read_frame().expect("level readback");
    let mut colors = std::collections::HashSet::new();
    for (index, &hit) in level_frame.gbuffer.hit.iter().enumerate() {
        if hit == 0 {
            continue;
        }
        let i = index * 3;
        colors.insert((
            level_frame.image.pixels[i],
            level_frame.image.pixels[i + 1],
            level_frame.image.pixels[i + 2],
        ));
    }
    assert!(
        colors.len() >= 2,
        "level view shows only {} level colours",
        colors.len()
    );

    let counters = stack.counters().expect("counters");
    assert!(counters.bricks_per_ray() > 0.0);
    assert!(counters.segments_per_ray() > 1.0);
}

/// Renders `clipmap` for `scene` and compares it with the teacher at the same
/// camera. Returns `(hit IoU, fraction of teacher hits the clipmap missed,
/// fraction of shared hits at least 5 cm deeper)`.
#[allow(clippy::too_many_arguments)]
fn compare_with_teacher(
    ctx: &GpuContext,
    scene: &Node,
    list: &EditList,
    index: &EditIndex,
    clipmap: Clipmap,
    width: u32,
    height: u32,
    camera: &Camera,
    settings: &RenderSettings,
) -> (f64, f64, f64) {
    let plan = ClipmapPlan::plan(scene, clipmap, atlas_capacity(512)).expect("clipmap plan");
    let config = ClipmapRenderConfig {
        width,
        height,
        atlas_side: 512,
        step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    };
    let mut renderer = ClipmapRenderer::new(ctx.device(), ctx.queue(), list, index, plan, config)
        .expect("clipmap renderer");
    renderer.build().expect("clipmap bake");
    let camera = *camera;
    renderer
        .render(&camera, settings, DebugView::Shaded)
        .expect("clipmap render");
    let frame = renderer.read_frame().expect("clipmap readback");

    let teacher_frame = ctx
        .render_scene_gbuffer(scene, &camera, settings, DebugView::Shaded)
        .expect("teacher render");

    let mut either = 0usize;
    let mut either_hits = 0usize;
    let mut missed = 0usize;
    let mut shared = 0usize;
    let mut deeper = 0usize;
    for i in 0..teacher_frame.gbuffer.pixel_count() {
        let teacher_hit = teacher_frame.gbuffer.hit[i] == 1;
        let clip_hit = frame.gbuffer.hit[i] == 1;
        if teacher_hit {
            either_hits += 1;
        }
        if teacher_hit || clip_hit {
            either += 1;
        }
        if teacher_hit && clip_hit {
            shared += 1;
            if frame.gbuffer.depth[i] - teacher_frame.gbuffer.depth[i] > 0.05 {
                deeper += 1;
            }
        } else if teacher_hit {
            missed += 1;
        }
    }
    assert!(either > 0);
    let iou = shared as f64 / either as f64;
    (
        iou,
        missed as f64 / either_hits.max(1) as f64,
        deeper as f64 / shared.max(1) as f64,
    )
}

#[test]
fn gpu_fitted_clipmap_tracks_the_teacher_on_compact_scenes() {
    let ctx = context();
    let scene: Node = Preset::Csg.build();
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let camera = Camera {
        eye: Vec3::new(3.0, 2.2, 4.0),
        target: Vec3::ZERO,
        ..Camera::default()
    };
    let (config, focus) = sdf_core::fitted(&scene.aabb(), camera.eye, 9, Coverage::Ring);
    // Fitted mode must not regress to the world-scale stack.
    assert!(
        config.base_extent < 4.0,
        "fitted base {}",
        config.base_extent
    );
    assert!(focus.is_finite());
    let clipmap = Clipmap::around(config, focus).expect("clipmap");
    let (iou, missed, deeper) = compare_with_teacher(
        &ctx,
        &scene,
        &list,
        &index,
        clipmap,
        160,
        120,
        &camera,
        &settings(160, 120),
    );
    assert!(iou > 0.99, "hit IoU {iou}");
    assert!(
        missed < 0.01,
        "missed {:.2}% of teacher hits",
        missed * 100.0
    );
    assert!(
        deeper < 0.01,
        "deeper on {:.2}% of shared hits",
        deeper * 100.0
    );
}

#[test]
fn gpu_surface_exactly_on_a_brick_face_is_not_dropped() {
    // Base 16 centred on the csg bounds puts the rounded box's front face
    // exactly on a brick face. The planner's interval test used to round that
    // face just below zero, drop the solid-side brick, and leave a one-brick
    // hole that the tracer fell through.
    let ctx = context();
    let scene: Node = Preset::Csg.build();
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let camera = Camera {
        eye: Vec3::new(3.0, 2.2, 4.0),
        target: Vec3::ZERO,
        ..Camera::default()
    };
    let clipmap = Clipmap::around(
        ClipmapConfig {
            base_extent: 16.0,
            levels: 1,
            coverage: Coverage::Ring,
            ..ClipmapConfig::default()
        },
        scene.aabb().center(),
    )
    .expect("clipmap");
    // A 2 mm hit tolerance would accept the all-positive air-side brick at the
    // face and hide the dropped inner brick; use a tight one.
    let settings = RenderSettings {
        width: 320,
        height: 240,
        max_steps: 256,
        epsilon: 1e-4,
        max_distance: 400.0,
    };
    let (iou, missed, deeper) = compare_with_teacher(
        &ctx, &scene, &list, &index, clipmap, 320, 240, &camera, &settings,
    );
    assert!(iou > 0.99, "hit IoU {iou}");
    assert!(
        missed < 0.02,
        "missed {:.2}% of teacher hits",
        missed * 100.0
    );
    assert!(
        deeper < 0.02,
        "deeper on {:.2}% of shared hits",
        deeper * 100.0
    );
}

#[test]
fn gpu_pointer_grids_match_the_plan() {
    let ctx = context();
    let scene = compact_scene();
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let renderer = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        3,
        4.0,
        Vec3::ZERO,
        64,
        48,
    );
    let maps = renderer.read_maps().expect("maps readback");
    let grid = 64usize;
    let cells = grid * grid * grid;
    let levels = renderer.stats().levels;
    let mut checked = 0usize;
    for level in 0..levels {
        for cell in 0..cells {
            let coords = (
                (cell % grid) as u32,
                ((cell / grid) % grid) as u32,
                (cell / (grid * grid)) as u32,
            );
            let expected = renderer
                .slot_of(level as u32, coords)
                .unwrap_or(sdf_core::brickmap::EMPTY_SLOT);
            assert_eq!(
                maps[level * cells + cell],
                expected,
                "level {level} cell {cell} pointer grid disagrees with the plan"
            );
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn gpu_scaled_rings_keeps_the_geometry_inside_the_torus_hole() {
    // The torus-hole interval bug culled the upright ring and sphere from the
    // active list, leaving see-through gaps that the teacher does not have.
    let ctx = context();
    let scene: Node = sdf_core::golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "scaled_rings")
        .map(|(_, scene)| scene)
        .expect("scaled_rings");
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let camera = Camera::new(
        Vec3::new(3.0, 2.2, 4.0),
        Vec3::ZERO,
        Vec3::Y,
        45.0_f64.to_radians(),
    );
    let (config, focus) = sdf_core::fitted(&scene.aabb(), camera.eye, 9, Coverage::Ring);
    let clipmap = Clipmap::around(config, focus).expect("clipmap");
    let (iou, missed, deeper) = compare_with_teacher(
        &ctx,
        &scene,
        &list,
        &index,
        clipmap,
        160,
        120,
        &camera,
        &settings(160, 120),
    );
    assert!(iou > 0.99, "hit IoU {iou}");
    assert!(
        missed < 0.02,
        "missed {:.2}% of teacher hits",
        missed * 100.0
    );
    assert!(
        deeper < 0.02,
        "deeper on {:.2}% of shared hits",
        deeper * 100.0
    );
}

#[test]
fn gpu_full_nested_world_renders_the_same_surface_as_ring() {
    // Full nested *plans* the centre twice; traversal must still own each point
    // through its finest level. Before this, a level-7 brick over the city
    // became a wall in the sky in full mode and the two modes differed on 18 %
    // of pixels.
    use sdf_core::large_world::{LargeWorld, LargeWorldParams};
    let ctx = context();
    let world = LargeWorld::generate(LargeWorldParams::default());
    let scene = world.edits.to_node();
    let index = EditIndex::build(&world.edits);
    let pose = &world.poses[0];
    let camera = Camera::new(pose.eye, pose.target, Vec3::Y, 45.0_f64.to_radians());
    let settings = settings(160, 120);

    let mut frames = Vec::new();
    for coverage in [Coverage::Ring, Coverage::FullNested] {
        let clipmap = Clipmap::around(
            ClipmapConfig {
                coverage,
                ..ClipmapConfig::default()
            },
            pose.eye,
        )
        .expect("clipmap");
        let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512)).expect("plan");
        let mut renderer = ClipmapRenderer::new(
            ctx.device(),
            ctx.queue(),
            &world.edits,
            &index,
            plan,
            ClipmapRenderConfig {
                width: 160,
                height: 120,
                atlas_side: 512,
                step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
                normals: sdf_gpu::ClipmapNormalSource::default(),
            },
        )
        .expect("renderer");
        renderer.build().expect("bake");
        renderer
            .render(&camera, &settings, DebugView::Shaded)
            .expect("render");
        frames.push(renderer.read_frame().expect("readback"));
    }

    let (ring, full) = (&frames[0], &frames[1]);
    let mut mismatched = 0usize;
    let mut deeper = 0usize;
    for i in 0..ring.gbuffer.pixel_count() {
        let a = ring.gbuffer.hit[i] == 1;
        let b = full.gbuffer.hit[i] == 1;
        if a != b {
            mismatched += 1;
        } else if a && (ring.gbuffer.depth[i] - full.gbuffer.depth[i]).abs() > 0.1 {
            deeper += 1;
        }
    }
    assert!(
        mismatched <= 2,
        "{mismatched} hit/miss differences between ring and full nested"
    );
    assert!(
        deeper <= 2,
        "{deeper} depth differences between ring and full nested"
    );
}

#[test]
fn gpu_camera_on_a_shell_boundary_tracks_the_teacher() {
    // Camera exactly on a level face and exactly on a level corner. These are
    // the shell-entry cases where a t_enter/t_exit tie could skip a level.
    let ctx = context();
    let scene: Node = Node::union([
        Node::sphere(1.0),
        Node::translate(
            Vec3::new(0.0, -1.0, 0.0),
            Node::cuboid(Vec3::new(3.0, 0.2, 3.0)),
        ),
    ]);
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let clipmap = Clipmap::around(
        ClipmapConfig {
            base_extent: 4.0,
            levels: 4,
            coverage: Coverage::Ring,
            ..ClipmapConfig::default()
        },
        Vec3::ZERO,
    )
    .expect("clipmap");
    let tight = RenderSettings {
        width: 160,
        height: 120,
        max_steps: 512,
        epsilon: 1e-4,
        max_distance: 100.0,
    };

    for (label, eye, target) in [
        ("face", Vec3::new(2.0, 0.0, 0.0), Vec3::new(-2.0, 0.0, 0.0)),
        ("corner", Vec3::new(2.0, 2.0, 2.0), Vec3::ZERO),
        (
            "grazing",
            Vec3::new(2.0, 0.1, 0.0),
            Vec3::new(-2.0, 0.1, 0.0),
        ),
    ] {
        let camera = Camera {
            eye,
            target,
            ..Camera::default()
        };
        let (iou, missed, deeper) = compare_with_teacher(
            &ctx,
            &scene,
            &list,
            &index,
            clipmap.clone(),
            160,
            120,
            &camera,
            &tight,
        );
        assert!(iou > 0.99, "{label}: hit IoU {iou}");
        assert!(
            missed < 0.02,
            "{label}: missed {:.2}% of teacher hits",
            missed * 100.0
        );
        assert!(
            deeper < 0.02,
            "{label}: deeper on {:.2}% of shared hits",
            deeper * 100.0
        );
    }
}

/// Median normal error against the exact teacher, over pixels where both paths
/// hit the same surface (1 % + 5 cm depth agreement).
fn median_normal_error(clip: &sdf_core::GBuffer, teacher: &sdf_core::GBuffer) -> (f64, usize) {
    let mut angles = Vec::new();
    for i in 0..teacher.pixel_count() {
        if teacher.hit[i] != 1 || clip.hit[i] != 1 {
            continue;
        }
        let b = f64::from(teacher.depth[i]);
        if (f64::from(clip.depth[i]) - b).abs() > 0.05 + 0.01 * b.abs() {
            continue;
        }
        let a = clip.normal[i];
        let c = teacher.normal[i];
        let dot = (a[0] * c[0] + a[1] * c[1] + a[2] * c[2]).clamp(-1.0, 1.0);
        angles.push(f64::from(dot.acos().to_degrees()));
    }
    angles.sort_by(|x, y| x.total_cmp(y));
    let median = angles
        .get(angles.len() / 2)
        .copied()
        .unwrap_or(f64::INFINITY);
    (median, angles.len())
}

/// The normal atlas exists to remove the R8 forward-difference floor on curved
/// surfaces, so it must beat the field gradient against the exact teacher. The
/// comparison is a median, which ignores the ill-posed tails (box creases, thin
/// rails, grazing pixels) that both paths get wrong for different reasons.
#[test]
fn gpu_normal_atlas_beats_the_field_gradient() {
    assert_eq!(
        sdf_gpu::ClipmapNormalSource::default(),
        sdf_gpu::ClipmapNormalSource::Field,
        "the analytic gradient is the product default; the atlas is opt-in"
    );
    let ctx = context();
    let scene = compact_scene();
    let list = EditList::from_node(&scene).expect("flatten");
    let index = EditIndex::build(&list);
    let eye = Vec3::new(3.0, 2.2, 4.0);
    let camera = Camera {
        eye,
        target: Vec3::ZERO,
        ..Camera::default()
    };
    let settings = settings(160, 120);
    let fitted = sdf_core::fitted(&scene.aabb(), eye, 4, Coverage::Ring);
    let (clipmap_config, focus) = fitted;

    let mut medians = Vec::new();
    for source in [
        sdf_gpu::ClipmapNormalSource::Field,
        sdf_gpu::ClipmapNormalSource::Atlas,
    ] {
        let clipmap = Clipmap::around(clipmap_config, focus).expect("clipmap");
        let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512)).expect("plan");
        let config = ClipmapRenderConfig {
            width: 160,
            height: 120,
            atlas_side: 512,
            step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
            normals: source,
        };
        let mut renderer =
            ClipmapRenderer::new(ctx.device(), ctx.queue(), &list, &index, plan, config)
                .expect("renderer");
        renderer.build().expect("bake");
        let stats = renderer.stats();
        assert_eq!(stats.normals, source);
        if source == sdf_gpu::ClipmapNormalSource::Atlas {
            assert!(
                stats.normal_atlas_bytes > 0,
                "atlas mode must reserve memory"
            );
            assert!(
                stats.normal_atlas_bytes == 4 * 512u64.pow(3),
                "one Rgba8 texel per field voxel, got {}",
                stats.normal_atlas_bytes
            );
        } else {
            assert_eq!(stats.normal_atlas_bytes, 0);
        }
        renderer
            .render(&camera, &settings, DebugView::Shaded)
            .expect("render");
        let frame = renderer.read_frame().expect("readback");
        let teacher = ctx
            .render_scene_gbuffer(&scene, &camera, &settings, DebugView::Shaded)
            .expect("teacher");
        let (median, samples) = median_normal_error(&frame.gbuffer, &teacher.gbuffer);
        assert!(samples > 2000, "only {samples} comparable pixels");
        medians.push(median);
    }
    let (field, atlas) = (medians[0], medians[1]);
    println!(
        "normal p50 vs teacher: field {field:.3} deg, atlas {atlas:.3} deg ({:.1}x)",
        field / atlas.max(1e-6)
    );
    assert!(
        atlas < field * 0.5,
        "atlas median {atlas:.3} deg should be under half the field gradient's {field:.3} deg"
    );
    assert!(atlas < 0.6, "atlas median {atlas:.3} deg is too high");
}

/// Repeated consolidation creates steep, sampled gradients. Independently
/// baked neighbouring bricks must agree on their shared surface normals.
#[test]
fn gpu_deformed_normal_atlas_agrees_across_brick_faces() {
    use sdf_core::{DeformField, Warp};
    use std::{collections::HashMap, sync::Arc};

    let ctx = context();
    let mut field = DeformField::with_lattice_scale(2);
    for i in 0..6 {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        let delta = Vec3::new(sign * 0.15, 0.03, 0.0);
        let centre = Vec3::new(sign * 0.10, 0.20, 2.38) + delta;
        let warp = Warp::grab(centre, 0.35, delta).unwrap();
        field = field.appended(warp).consolidated();
    }
    let field = Arc::new(field);
    let base = Node::Deform {
        field: field.clone(),
        child: Box::new(Node::sphere(2.4)),
    };
    // A later undeformed dab exercises distinct active lists and interpolation
    // of the stencil width across a smooth CSG blend.
    let dab = Node::translate(Vec3::new(0.20, 0.20, 2.40), Node::sphere(0.12));
    let blend = 0.06;
    let mut list = EditList::new(base.clone());
    list.push(sdf_core::EditOp::SmoothUnion { k: blend }, dab.clone());
    let scene = list.to_node();
    let index = EditIndex::build(&list);
    let focus = Vec3::new(0.0, 0.2, 2.4);
    let clipmap = Clipmap::around(clipmap_config(1, Coverage::Ring, 4.0), focus).unwrap();
    let level = *clipmap.level(0).unwrap();
    let (cx, cy, cz) = level.brick_coords(focus).unwrap();
    let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(256)).unwrap();
    let mut renderer = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &list,
        &index,
        plan,
        ClipmapRenderConfig {
            width: 64,
            height: 64,
            atlas_side: 256,
            step_scale: 1.0 / scene.lipschitz() as f32,
            normals: sdf_gpu::ClipmapNormalSource::Atlas,
        },
    )
    .unwrap();
    renderer.build().unwrap();

    let mut cached = HashMap::new();
    let mut compared = 0;
    let mut wide = 0;
    let mut worst = 0_u8;
    let mut worst_reference = 0_u8;
    for z in cz - 2..=cz + 1 {
        for y in cy - 4..=cy + 4 {
            for x in cx - 4..=cx + 4 {
                let Some(slot) = renderer.slot_of(0, (x, y, z)) else {
                    continue;
                };
                for axis in 0..3 {
                    let mut other = [x, y, z];
                    other[axis] += 1;
                    let Some(neighbour) = renderer.slot_of(0, (other[0], other[1], other[2]))
                    else {
                        continue;
                    };
                    for key in [slot, neighbour] {
                        cached
                            .entry(key)
                            .or_insert_with(|| renderer.read_brick_normals(key).unwrap());
                    }
                    let a = &cached[&slot];
                    let b = &cached[&neighbour];
                    for v in 0..8 {
                        for u in 0..8 {
                            let mut corner = [0; 3];
                            corner[axis] = 7;
                            corner[(axis + 1) % 3] = u;
                            corner[(axis + 2) % 3] = v;
                            let p = renderer
                                .sample_position(0, (x, y, z), (corner[0], corner[1], corner[2]))
                                .unwrap();
                            if scene.eval(p).abs() > 2.0 * level.cell_size() {
                                continue;
                            }
                            let offset = |c: [u32; 3]| 4 * (c[0] + 8 * (c[1] + 8 * c[2])) as usize;
                            let first = offset(corner);
                            corner[axis] = 0;
                            let second = offset(corner);
                            let h = level.cell_size();
                            let gradient_at = |radius: f64| {
                                let step = radius * h;
                                Vec3::new(
                                    scene.eval(p + Vec3::X * step) - scene.eval(p - Vec3::X * step),
                                    scene.eval(p + Vec3::Y * step) - scene.eval(p - Vec3::Y * step),
                                    scene.eval(p + Vec3::Z * step) - scene.eval(p - Vec3::Z * step),
                                ) / radius
                            };
                            // Independent reference for the deformation-aware
                            // centered differences and fractional width blend.
                            let target = (0.5 * field.spacing() / h).clamp(1.0, 4.0);
                            let amount = (field.map(p) - p).length();
                            let t = (amount / (0.25 * field.spacing())).clamp(0.0, 1.0);
                            let radius = 1.0 + (target - 1.0) * t * t * (3.0 - 2.0 * t);
                            let weight =
                                (0.5 + 0.5 * (base.eval(p) - dab.eval(p)) / blend).clamp(0.0, 1.0);
                            let radius = radius * (1.0 - weight) + weight;
                            wide += usize::from(radius >= 2.0);
                            let gradient = gradient_at(radius.floor())
                                .lerp(gradient_at(radius.ceil()), radius.fract())
                                .normalize();
                            for component in 0..3 {
                                worst =
                                    worst.max(a[first + component].abs_diff(b[second + component]));
                                let expected =
                                    ((gradient[component] * 0.5 + 0.5) * 255.0).round() as u8;
                                worst_reference =
                                    worst_reference.max(a[first + component].abs_diff(expected));
                            }
                            compared += 1;
                        }
                    }
                }
            }
        }
    }
    println!(
        "compared {compared} surface face normals, maximum encoded channel delta {worst}, CPU reference {worst_reference}"
    );
    assert!(compared > 1000, "insufficient shared face samples");
    assert!(wide > 1000, "insufficient widened stencil samples: {wide}");
    assert!(
        worst <= 1,
        "shared face normals differ by {worst} RGBA8 steps"
    );
    assert!(
        worst_reference <= 1,
        "centered gradient differs by {worst_reference} RGBA8 steps"
    );
}

#[test]
fn gpu_live_pipe_follows_camera_inside_unbaked_solid_bricks() {
    use sdf_core::player::CutPipe;

    let ctx = context();
    let focus = Vec3::new(32.0, 0.0, 0.0);
    let scene = Node::translate(
        focus - Vec3::Z * 16.0,
        Node::cuboid(Vec3::new(5.0, 3.0, 16.0)),
    );
    let list = EditList::new(scene.clone());
    let index = EditIndex::build(&list);
    let renderer = build_renderer(
        &ctx,
        &list,
        &index,
        &scene,
        Coverage::Ring,
        2,
        32.0,
        focus,
        41,
        41,
    );
    let settings = settings(41, 41);
    let eye = focus + Vec3::Z * 2.0;
    let start = Camera::new(eye, eye - Vec3::Z, Vec3::Y, 0.8);
    let depth = || renderer.read_depth_at(20, 20).unwrap().unwrap();
    let render = |camera: &Camera, walking| {
        let pipe = CutPipe::from_camera(camera, walking);
        renderer
            .render_with_cut_pipe(camera, &settings, DebugView::Depth, &scene, pipe)
            .unwrap();
        for x in [20, 24] {
            let ray = camera.ray((x as f64 + 0.5) / 41.0, 0.5, 1.0);
            let (mut inside, mut outside) = (0.0, 10.0);
            for _ in 0..24 {
                let sample = (inside + outside) * 0.5;
                if pipe.distance(ray.at(sample)) < 0.0 {
                    inside = sample;
                } else {
                    outside = sample;
                }
            }
            let actual = f64::from(renderer.read_depth_at(x, 20).unwrap().unwrap());
            assert!((actual - outside).abs() < 0.01, "{actual} vs {outside}");
        }
    };

    render(&start, false);
    assert!((depth() - 8.0).abs() < 0.01);
    for advance in [1.0, 8.0] {
        let eye = eye - Vec3::Z * advance;
        render(&Camera::new(eye, eye - Vec3::Z, Vec3::Y, 0.8), false);
    }
    let pitched = Camera::new(eye, eye - Vec3::Z + Vec3::Y * 0.3, Vec3::Y, 0.8);
    render(&pitched, true);

    renderer
        .render(&start, &settings, DebugView::Depth)
        .unwrap();
    assert!((depth() - 2.0).abs() < 0.05);
}
