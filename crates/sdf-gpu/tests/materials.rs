//! Clipmap material render checks. These run the WGSL bake/trace path on Metal.

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::revision::EditSession;
use sdf_core::{Camera, EditList, EditOp, Material, Node, RenderSettings, Vec3};
use sdf_gpu::{
    ClipmapMaterialSampling, ClipmapNormalSource, ClipmapRenderConfig, ClipmapRenderer, DebugView,
    GpuContext,
};

fn context() -> GpuContext {
    GpuContext::new().expect("GPU context")
}

fn settings(width: u32, height: u32) -> RenderSettings {
    RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 0.002,
        max_distance: 100.0,
    }
}

fn render(
    list: &EditList,
    width: u32,
    height: u32,
    sampling: ClipmapMaterialSampling,
) -> sdf_gpu::GpuFrame {
    let ctx = context();
    let scene = list.to_node();
    let clipmap = Clipmap::around(
        ClipmapConfig {
            base_extent: 8.0,
            levels: 2,
            coverage: Coverage::Ring,
            ..ClipmapConfig::default()
        },
        Vec3::ZERO,
    )
    .expect("clipmap");
    let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(256)).expect("plan");
    let config = ClipmapRenderConfig {
        width,
        height,
        atlas_side: 256,
        step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
        normals: Default::default(),
    };
    let renderer = ClipmapRenderer::new_baked_list(
        ctx.device(),
        ctx.queue(),
        list,
        plan,
        config,
        None,
        sampling,
    )
    .expect("renderer");
    if sampling == ClipmapMaterialSampling::Hit {
        assert_eq!(renderer.material_atlas_bytes(), 0);
    }
    let camera = Camera::new(
        Vec3::new(2.6, 2.2, 3.4),
        Vec3::new(0.2, 0.0, 0.0),
        Vec3::Y,
        0.7,
    );
    renderer
        .render(&camera, &settings(width, height), DebugView::Shaded)
        .expect("render");
    renderer.read_frame().expect("readback")
}

fn scene(material: bool) -> EditList {
    let mut list = EditList::new(Node::sphere(1.0));
    let material = if material {
        let id = list
            .add_material(Material::new([190, 196, 210], 1.0, 0.18))
            .expect("material");
        Some(id)
    } else {
        None
    };
    list.push_with_material(
        EditOp::SmoothUnion { k: 0.35 },
        Node::translate(Vec3::new(0.9, 0.25, 0.2), Node::sphere(0.55)),
        material,
    );
    list
}

#[test]
fn gpu_material_scene_bakes_and_renders() {
    let plain = render(&scene(false), 160, 120, ClipmapMaterialSampling::Reduced);
    let material = render(&scene(true), 160, 120, ClipmapMaterialSampling::Reduced);
    assert!(material.gbuffer.hit.iter().any(|hit| *hit != 0));
    assert_ne!(
        plain.image.pixels, material.image.pixels,
        "an explicit material must change the shaded image"
    );
}

#[test]
fn gpu_hit_material_keeps_hard_seams_and_blends_smooth_unions() {
    let render_union = |op| {
        let mut list = EditList::default();
        let blue = list
            .add_material(Material::new([2, 2, 235], 0.0, 0.95))
            .unwrap();
        let red = list
            .add_material(Material::new([235, 2, 2], 0.0, 0.95))
            .unwrap();
        list.push_with_material(
            EditOp::Union,
            Node::translate(Vec3::new(-0.49, 0.0, 0.0), Node::sphere(0.9)),
            Some(blue),
        );
        list.push_with_material(
            op,
            Node::translate(Vec3::new(0.62, 0.0, 0.25), Node::sphere(0.85)),
            Some(red),
        );
        render(&list, 160, 120, ClipmapMaterialSampling::Hit)
    };
    let hard = render_union(EditOp::Union);
    let smooth = render_union(EditOp::SmoothUnion { k: 0.48 });
    let count_colours = |frame: &sdf_gpu::GpuFrame| {
        frame
            .image
            .pixels
            .chunks_exact(3)
            .zip(&frame.gbuffer.hit)
            .filter(|(_, hit)| **hit != 0)
            .fold([0; 3], |mut counts, (pixel, _)| {
                let [r, g, b] = [pixel[0] as i16, pixel[1] as i16, pixel[2] as i16];
                counts[0] += usize::from(r > b + 40);
                counts[1] += usize::from(b > r + 40);
                counts[2] += usize::from(r > g + 35 && b > g + 35);
                counts
            })
    };
    let [red, blue, mixed] = count_colours(&hard);
    assert!(
        red > 100 && blue > 100,
        "both solid colours should be visible"
    );
    assert_eq!(
        mixed, 0,
        "a hard union must not interpolate material colours"
    );
    assert!(
        count_colours(&smooth)[2] > 100,
        "a smooth union must leave a visible blend of the two colours"
    );
}

#[test]
fn gpu_streaming_material_revision_enables_the_material_atlas() {
    check_streaming_material_replacement(ClipmapMaterialSampling::Geometry);
}

#[test]
fn gpu_streaming_hit_material_follows_the_published_revision() {
    check_streaming_material_replacement(ClipmapMaterialSampling::Hit);
}

fn check_streaming_material_replacement(sampling: ClipmapMaterialSampling) {
    let ctx = GpuContext::new().expect("GPU context");
    let base = Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ]);
    let eye = Vec3::new(0.0, 5.0, 12.0);
    let clipmap = Clipmap::around(
        ClipmapConfig {
            base_extent: 16.0,
            levels: 2,
            coverage: Coverage::Ring,
            ..ClipmapConfig::default()
        },
        eye,
    )
    .expect("clipmap");
    let plan = ClipmapPlan::plan(&base, clipmap, atlas_capacity(256)).expect("plan");
    let config = ClipmapRenderConfig {
        width: 128,
        height: 96,
        atlas_side: 256,
        step_scale: 1.0 / base.lipschitz().max(1.0) as f32,
        normals: ClipmapNormalSource::Field,
    };
    let list = EditList::from_node(&base).expect("edit list");
    let mut renderer = ClipmapRenderer::new_baked_list(
        ctx.device(),
        ctx.queue(),
        &list,
        plan,
        config,
        Some(&sdf_platform_native::NATIVE),
        sampling,
    )
    .expect("streaming renderer");
    assert!(!renderer.stats().materials);
    assert_eq!(renderer.stats().material_atlas_bytes, 0);

    let mut session = EditSession::new(base).expect("session");
    let metal = session
        .add_material(Material::new([190, 196, 210], 1.0, 0.18))
        .expect("material");
    let handle = session.add_with_material(
        EditOp::SmoothUnion { k: 0.4 },
        Node::translate(Vec3::new(0.0, 1.5, 0.0), Node::sphere(1.0)),
        Some(metal),
    );
    let revision = session.freeze();
    renderer.queue_revision(revision.clone());
    let direction = (Vec3::ZERO - eye).normalize_or_zero();
    let mut published = false;
    for _ in 0..4000 {
        let step = renderer
            .stream_step(&revision.scene, eye, direction, 45.0_f64.to_radians(), 4096)
            .expect("stream step");
        if let Some(failed) = &step.failed {
            panic!("material revision failed: {failed}");
        }
        if step
            .published
            .as_ref()
            .is_some_and(|published| published.revision == revision.number)
        {
            published = true;
            break;
        }
    }
    assert!(published, "material revision never published");
    let stats = renderer.stats();
    if sampling == ClipmapMaterialSampling::Geometry {
        assert!(stats.materials, "material atlas was not enabled lazily");
        assert_eq!(stats.material_atlas_bytes, 2 * 4 * 256u64.pow(3));
    } else {
        assert_eq!(stats.material_atlas_bytes, 0);
    }
    let camera = Camera::new(eye, Vec3::ZERO, Vec3::Y, 45.0_f64.to_radians());
    renderer
        .render(&camera, &settings(128, 96), DebugView::Shaded)
        .expect("render after lazy material enable");
    let frame = renderer.read_frame().expect("readback");
    assert!(frame.gbuffer.hit.iter().any(|hit| *hit != 0));

    // A material-only replacement must rebake the affected bricks even though
    // the geometry is unchanged, and the image must change.
    assert!(session.replace_material(handle, None));
    let revision = session.freeze();
    renderer.queue_revision(revision.clone());
    let mut republished = false;
    let mut material_only_baked = 0usize;
    for _ in 0..4000 {
        let step = renderer
            .stream_step(&revision.scene, eye, direction, 45.0_f64.to_radians(), 4096)
            .expect("stream step");
        if let Some(failed) = &step.failed {
            panic!("material-only revision failed: {failed}");
        }
        material_only_baked += step.baked;
        if step
            .published
            .as_ref()
            .is_some_and(|published| published.revision == revision.number)
        {
            republished = true;
            break;
        }
    }
    assert!(republished, "material-only revision never published");
    assert!(
        material_only_baked > 0,
        "material-only change rebaked nothing"
    );
    assert!(
        material_only_baked < stats.total_slots,
        "material-only change rebaked {material_only_baked} of {} bricks",
        stats.total_slots
    );
    renderer
        .render(&camera, &settings(128, 96), DebugView::Shaded)
        .expect("render after material removal");
    let removed = renderer.read_frame().expect("readback");
    assert_ne!(
        frame.image.pixels, removed.image.pixels,
        "removing the material must change the shaded image"
    );
}

#[test]
fn gpu_material_bake_matches_the_cpu_fold() {
    check_material_bake(ClipmapMaterialSampling::Reduced, 4);
    check_material_bake(ClipmapMaterialSampling::Geometry, 8);
}

fn check_material_bake(sampling: ClipmapMaterialSampling, samples_per_axis: u32) {
    let ctx = GpuContext::new().expect("GPU context");
    let mut list = EditList::new(Node::sphere(2.0));
    let metal = list
        .add_material(Material::new([190, 196, 210], 1.0, 0.18))
        .expect("material");
    let center = Vec3::new(2.2, 0.0, 0.0);
    list.push_with_material(
        EditOp::SmoothUnion { k: 0.7 },
        Node::translate(center, Node::sphere(0.9)),
        Some(metal),
    );
    let scene = list.to_node();
    let clipmap = Clipmap::around(
        ClipmapConfig {
            base_extent: 8.0,
            levels: 2,
            coverage: Coverage::Ring,
            ..ClipmapConfig::default()
        },
        Vec3::ZERO,
    )
    .expect("clipmap");
    let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(256)).expect("plan");
    let config = ClipmapRenderConfig {
        width: 64,
        height: 48,
        atlas_side: 256,
        step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
        normals: ClipmapNormalSource::Field,
    };
    let renderer = ClipmapRenderer::new_baked_list(
        ctx.device(),
        ctx.queue(),
        &list,
        plan,
        config,
        None,
        sampling,
    )
    .expect("renderer");
    let (origin, brick_size) = renderer.level_frame(0).expect("level 0");
    let h = brick_size / 7.0;

    // Find a level-0 brick under a point in the smooth-union blend. The first
    // few points straddle the seam, so the brick's samples must include
    // partial coverage rather than only 0/1.
    let mut found = None;
    for point in [
        Vec3::new(1.84, 1.07, 0.0),
        Vec3::new(1.84, -1.07, 0.0),
        Vec3::new(1.98, 1.01, 0.0),
        center + Vec3::X * 0.9,
    ] {
        let coords = Vec3::new(
            ((point.x - origin.x) / brick_size).floor(),
            ((point.y - origin.y) / brick_size).floor(),
            ((point.z - origin.z) / brick_size).floor(),
        );
        let coords = (
            coords.x.max(0.0) as u32,
            coords.y.max(0.0) as u32,
            coords.z.max(0.0) as u32,
        );
        if let Some(slot) = renderer.slot_of(0, coords) {
            found = Some((coords, slot));
            break;
        }
    }
    let (coords, slot) = found.expect("materialized level-0 brick");
    let (a, b) = renderer
        .read_material_brick(slot)
        .expect("material readback");
    let side = samples_per_axis;
    let bytes = side.pow(3) as usize * 4;
    assert_eq!((a.len(), b.len()), (bytes, bytes));
    let brick_min = origin
        + Vec3::new(
            f64::from(coords.0),
            f64::from(coords.1),
            f64::from(coords.2),
        ) * brick_size;
    let mut max_coverage = 0.0f64;
    let mut min_coverage = 1.0f64;
    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let corner = (x + side * (y + side * z)) as usize;
                let gpu = |buf: &[u8]| -> [f64; 4] {
                    let i = corner * 4;
                    [
                        f64::from(buf[i]) / 255.0,
                        f64::from(buf[i + 1]) / 255.0,
                        f64::from(buf[i + 2]) / 255.0,
                        f64::from(buf[i + 3]) / 255.0,
                    ]
                };
                let ma = gpu(&a);
                let mb = gpu(&b);
                let point = brick_min
                    + Vec3::new(f64::from(x), f64::from(y), f64::from(z))
                        * (7.0 * h / f64::from(side - 1));
                let cpu = list.eval_material(point);
                max_coverage = max_coverage.max(cpu.coverage);
                min_coverage = min_coverage.min(cpu.coverage);
                let coverage_error = (ma[3] - cpu.coverage).abs();
                let metal_error = (mb[0] - cpu.metalness).abs();
                let rough_error = (mb[1] - cpu.roughness).abs();
                assert!(
                    coverage_error <= 2.5 / 255.0,
                    "coverage {:.4} vs GPU {:.4} at corner {corner}",
                    cpu.coverage,
                    ma[3]
                );
                assert!(
                    metal_error <= 2.5 / 255.0,
                    "metalness {:.4} vs GPU {:.4} at corner {corner}",
                    cpu.metalness,
                    mb[0]
                );
                assert!(
                    rough_error <= 2.5 / 255.0,
                    "roughness {:.4} vs GPU {:.4} at corner {corner}",
                    cpu.roughness,
                    mb[1]
                );
                let cpu_albedo = [cpu.albedo.x, cpu.albedo.y, cpu.albedo.z];
                for (channel, cpu_channel) in cpu_albedo.into_iter().enumerate() {
                    let gpu_linear = ma[channel].powf(2.2);
                    assert!(
                        (gpu_linear - cpu_channel).abs() <= 0.02,
                        "albedo channel {channel}: CPU {cpu_channel:.4} vs GPU {gpu_linear:.4} at corner {corner}"
                    );
                }
            }
        }
    }
    assert!(
        min_coverage > 0.05 && max_coverage < 0.95 && max_coverage - min_coverage > 0.05,
        "the sampled brick does not cover a material-blend gradient ({min_coverage:.3}..{max_coverage:.3})"
    );
}

#[test]
fn gpu_material_alias_copies_material_bricks() {
    use sdf_core::brickmap::BRICK_GRID;
    use std::collections::HashSet;

    let ctx = GpuContext::new().expect("GPU context");
    let base = Node::intersection([
        Node::sphere(12.0),
        Node::plane(Vec3::new(0.0, 1.0, 0.0), 0.0),
    ]);
    let clipmap = Clipmap::around(
        ClipmapConfig {
            base_extent: 16.0,
            levels: 2,
            grid: BRICK_GRID,
            focus_bias: 0.0,
            coverage: Coverage::RingRegions(2),
        },
        Vec3::ZERO,
    )
    .expect("clipmap");
    let plan = ClipmapPlan::plan(&base, clipmap, atlas_capacity(512)).expect("plan");
    let fallback_level = plan.clipmap.levels().len() as u32 - 1;
    assert_eq!(
        plan.clipmap
            .world_fallback()
            .expect("fallback")
            .brick_size(),
        plan.clipmap.level(1).expect("level").brick_size(),
        "fixture needs a coincident fixed fallback lattice"
    );
    let config = ClipmapRenderConfig {
        width: 64,
        height: 48,
        atlas_side: 512,
        step_scale: 1.0 / base.lipschitz().max(1.0) as f32,
        normals: ClipmapNormalSource::Field,
    };
    let mut renderer =
        ClipmapRenderer::new_streaming(ctx.device(), ctx.queue(), &base, plan, config)
            .expect("streaming renderer");
    renderer
        .stream_step(&base, Vec3::ZERO, Vec3::Y, 0.8, 8192)
        .expect("initial stream step");
    let old_fallback_slots: HashSet<u32> = renderer
        .stream()
        .unwrap()
        .published_cells(fallback_level as usize)
        .unwrap()
        .iter()
        .copied()
        .collect();

    let list = EditList::from_node(&base).expect("edit list");
    let mut session = EditSession::from_edit_list(list);
    let metal = session
        .add_material(Material::new([190, 196, 210], 1.0, 0.2))
        .expect("material");
    session.add_with_material(
        EditOp::Union,
        Node::translate(Vec3::new(0.0, 3.0, 0.0), Node::sphere(1.0)),
        Some(metal),
    );
    let revision = session.freeze();
    assert!(renderer.queue_revision(revision.clone()));
    let mut copied = 0usize;
    let mut published = false;
    for _ in 0..200 {
        let step = renderer
            .stream_step(&revision.scene, Vec3::ZERO, Vec3::Y, 0.8, 8192)
            .expect("stream step");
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
    assert!(published, "materialized revision never published");
    assert!(renderer.material_atlas_bytes() > 0);
    if renderer.classify_mode() == sdf_gpu::ClassifyMode::Off {
        assert!(copied > 0, "the fixed fallback rebaked coincident bricks");
    }

    let clipmap = renderer.stream().unwrap().clipmap();
    let moving = clipmap.level(1).expect("moving level");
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
                let (moving_a, moving_b) = renderer
                    .read_material_brick(moving_slot)
                    .expect("moving material");
                let (copied_a, copied_b) = renderer
                    .read_material_brick(fallback_slot)
                    .expect("fallback material");
                assert_eq!(
                    (moving_a, moving_b),
                    (copied_a, copied_b),
                    "copied material differs at ({x}, {y}, {z})"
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
fn gpu_deformation_bake_and_hit_material_follow_the_cpu_field() {
    use sdf_core::{DeformField, Warp};
    use std::sync::Arc;

    let mut field = DeformField::default();
    for _ in 0..11 {
        field = field.appended(
            Warp::grab(
                Vec3::new(0.88, 0.13, 0.46),
                0.65,
                Vec3::new(-0.04, 0.01, 0.025),
            )
            .unwrap(),
        );
    }
    assert!(field.bricks().count() > 0);
    assert!(!field.recent().is_empty());
    let field = Arc::new(field);
    let make_list = |deformed, warp_new| {
        let mut list = EditList::default();
        let blue = list
            .add_material(Material::new([2, 2, 235], 0.0, 0.95))
            .unwrap();
        let red = list
            .add_material(Material::new([235, 2, 2], 0.0, 0.95))
            .unwrap();
        let green = list
            .add_material(Material::new([2, 235, 2], 0.0, 0.95))
            .unwrap();
        let operand = |child| {
            if deformed {
                Node::Deform {
                    field: field.clone(),
                    child: Box::new(child),
                }
            } else {
                child
            }
        };
        list.push_with_material(EditOp::Union, operand(Node::sphere(1.0)), Some(blue));
        list.push_with_material(
            EditOp::Union,
            operand(Node::translate(
                Vec3::new(0.45, 0.2, 0.7),
                Node::sphere(0.5),
            )),
            Some(red),
        );
        // This operand is authored after the deformation. Its world-space
        // geometry and material must not reuse the previous map's coordinate.
        let fresh = Node::translate(Vec3::new(1.02, 0.13, 0.53), Node::sphere(0.22));
        let fresh = if warp_new { operand(fresh) } else { fresh };
        list.push_with_material(EditOp::Union, fresh, Some(green));
        list
    };
    let plain = make_list(false, false);
    let list = make_list(true, false);
    let wrongly_warped = make_list(true, true);
    let width = 160;
    let height = 120;
    let frame = render(&list, width, height, ClipmapMaterialSampling::Hit);
    let camera = Camera::new(
        Vec3::new(2.6, 2.2, 3.4),
        Vec3::new(0.2, 0.0, 0.0),
        Vec3::Y,
        0.7,
    );
    let scene = list.to_node();
    let wrong_scene = wrongly_warped.to_node();
    let mut checked = 0;
    let mut correct = 0;
    let mut moved_seam = 0;
    let mut correct_moved = 0;
    let mut fresh_seam = 0;
    let mut correct_fresh = 0;
    let dominant = |color: Vec3| {
        if color.x > color.y && color.x > color.z {
            0
        } else if color.y > color.z {
            1
        } else {
            2
        }
    };
    for (index, pixel) in frame.image.pixels.chunks_exact(3).enumerate() {
        if frame.gbuffer.hit[index] == 0 {
            continue;
        }
        let x = index % width as usize;
        let y = index / width as usize;
        let ray = camera.ray(
            (x as f64 + 0.5) / width as f64,
            (y as f64 + 0.5) / height as f64,
            width as f64 / height as f64,
        );
        let point = ray.at(frame.gbuffer.depth[index] as f64);
        let d = scene.eval(point).abs();
        let actual = dominant(Vec3::new(pixel[0] as f64, pixel[1] as f64, pixel[2] as f64));
        let expected = dominant(list.eval_material(point).albedo);
        let undeformed = dominant(plain.eval_material(point).albedo);
        let wrong = dominant(wrongly_warped.eval_material(point).albedo);
        checked += 1;
        correct += usize::from(d < 0.025 && actual == expected);
        if expected != undeformed {
            moved_seam += 1;
            correct_moved += usize::from(actual == expected);
        }
        if expected != wrong || (expected == 1 && wrong_scene.eval(point).abs() > 0.035) {
            fresh_seam += 1;
            correct_fresh += usize::from(d < 0.025 && actual == expected);
        }
    }
    eprintln!(
        "deformed geometry/material matches: {correct}/{checked}, moved material: {correct_moved}/{moved_seam}, new CSG: {correct_fresh}/{fresh_seam}"
    );
    assert!(checked > 1000, "visible geometry: {checked}");
    assert!(
        correct * 100 >= checked * 94,
        "packed geometry and hit material match: {correct}/{checked}"
    );
    assert!(
        moved_seam >= 8,
        "the deformation should move a visible material seam, found {moved_seam} pixels"
    );
    assert!(
        correct_moved * 100 >= moved_seam * 95,
        "moved material seam: {correct_moved}/{moved_seam}"
    );
    assert!(
        fresh_seam >= 8,
        "the fresh operand should expose an incorrect inherited map, found {fresh_seam} pixels"
    );
    assert!(
        correct_fresh * 100 >= fresh_seam * 95,
        "fresh CSG geometry and material: {correct_fresh}/{fresh_seam}"
    );
}
