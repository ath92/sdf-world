//! Serial core-planner benchmark for a smooth addition after Grab deformation.
//!
//! Builds the regular Clay Sphere with 20 smooth-union primitives, applies 18
//! Grab operations like the browser benchmark, then times one more 12 cm
//! smooth addition at the screen centre. The same probe is also run without
//! Grab operations. The stream uses a 2 ms edit planning slice, so `frames`
//! tracks how many slices the addition needs; the browser benchmark
//! (`scripts/sculpt_addition_bench.mjs`) measures the end-to-end frame latency.
//!
//! ```text
//! cargo run --release -p sdf-core --example sculpt_addition_bench
//! ```
//!
//! Look at the dirty-cell count, candidate bricks inside the deformation
//! support, the sample-bound seeding cost, and the published-bounds versus
//! actual-sample ranges printed for representative bricks. For deformed stacks
//! this example evaluates the same 8³ sample grid on the CPU and installs exact
//! per-brick sample bounds for bricks intersecting the deformation support,
//! mirroring the browser's GPU metadata readback before the dominance proof.
//! The CPU seeding is setup work, reported separately and not counted in plan
//! time; the browser reads these extrema directly from the bake.

use std::sync::OnceLock;
use std::time::Duration;

use sdf_core::bake::{active_edits, field_bounds};
use sdf_core::brickmap::{BRICK_CELLS, PRUNE_MARGIN_H};
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::clipmap_stream::{ClipmapStream, PlanBudget, PlanTimings, StreamView};
use sdf_core::edit::EditOp;
use sdf_core::examples::{
    SCULPT_FOCUS_BIAS, SCULPT_RADIUS, SCULPT_SCALE, SCULPT_STREAM_BASE_EXTENT,
    SCULPT_STREAM_LEVELS,
};
use sdf_core::platform::{Clock, Instant, Platform};
use sdf_core::revision::{EditSession, RevisionRef};
use sdf_core::{Aabb, Camera, Node, UNRESOLVED_SLOT, Vec3, Warp, brickmap::BRICK_GRID};

const W: f64 = 1280.0;
const H: f64 = 720.0;

struct RealClock;
impl Clock for RealClock {
    fn now(&self) -> Instant {
        static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
        let elapsed = EPOCH.get_or_init(std::time::Instant::now).elapsed();
        Instant::from_nanos(elapsed.as_nanos() as u64)
    }
}
static REAL_CLOCK: RealClock = RealClock;

struct BenchPlatform;
impl Platform for BenchPlatform {
    fn clock(&self) -> Option<&dyn Clock> {
        Some(&REAL_CLOCK)
    }
}
static BENCH: BenchPlatform = BenchPlatform;

fn camera() -> Camera {
    Camera {
        // Off-axis view from the sculpt opening distance, scaled with the sphere.
        eye: Vec3::new(3.8, 2.2, 5.2) * SCULPT_SCALE,
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y: 57.0_f64.to_radians(),
    }
}

fn screen_ray(camera: &Camera, x: f64, y: f64) -> sdf_core::Ray {
    let u = (x.floor() + 0.5) / W;
    let v = (y.floor() + 0.5) / H;
    camera.ray(u, v, W / H)
}

fn focal_px(camera: &Camera) -> f64 {
    H / (2.0 * (camera.fov_y * 0.5).tan()).max(1e-4)
}

struct Run {
    before: RevisionRef,
    after: RevisionRef,
    hit: Vec3,
    field_lipschitz: f64,
}

fn trace(session: &mut EditSession, ray: &sdf_core::Ray) -> Option<Vec3> {
    let revision = session.freeze();
    revision.scene.trace_deformed(ray).map(|(_, point)| point)
}

fn build(adds: usize, grabs: usize) -> Run {
    let mut session = EditSession::new(Node::sphere(SCULPT_RADIUS)).expect("session");
    let camera = camera();
    for i in 0..adds {
        let gx = i % 5;
        let gy = i / 5;
        let x = W * 0.5 + (gx as f64 - 2.0) * 95.0;
        let y = H * 0.5 + (gy as f64 - 2.0) * 75.0;
        let ray = screen_ray(&camera, x, y);
        let centre = trace(&mut session, &ray).expect("initial add ray hit");
        session.add(
            EditOp::SmoothUnion { k: 0.075 },
            Node::capsule(centre, centre, 0.15),
        );
    }

    let forward = (camera.target - camera.eye).normalize();
    let right = forward.cross(camera.up).normalize();
    let focal = focal_px(&camera);
    let brush = 0.30;
    for i in 1..=grabs {
        let press_x = W * 0.5 + if i % 2 == 0 { 4.0 } else { 0.0 };
        let press_y = H * 0.5;
        let ray = screen_ray(&camera, press_x, press_y);
        let centre = trace(&mut session, &ray).expect("grab press hit");
        let depth: f64 = (centre - camera.eye).dot(forward).max(0.01);
        let radius_px: f64 = brush * focal / depth;
        let distance: f64 = 40.0;
        let strength: f64 = 1.0;
        let scale = strength * radius_px / distance.max(radius_px);
        let radius_out_px = radius_px.max(distance * scale / 0.5);
        let metres_per_pixel = brush / radius_px;
        let dx_px = if i % 2 == 1 { 40.0 } else { -40.0 };
        let delta = right * (dx_px * scale * metres_per_pixel);
        let radius = radius_out_px * metres_per_pixel;
        let warp = Warp::grab(centre + delta, radius, delta).expect("grab warp");
        let state = session.deformation().appended(warp).consolidated();
        assert!(session.set_deformation(state), "set grab deformation");
    }

    let before = session.freeze();
    let before_lipschitz = before.scene.lipschitz();
    let ray = screen_ray(&camera, W * 0.5, H * 0.5);
    let hit = before.scene.trace_deformed(&ray).expect("probe ray hit").1;
    session.add(
        EditOp::SmoothUnion { k: 0.06 },
        Node::capsule(hit, hit, 0.12),
    );
    let after = session.freeze();
    Run {
        before,
        after,
        hit,
        field_lipschitz: before_lipschitz,
    }
}

struct FieldInfo {
    count: usize,
    lipschitz: f64,
    max_displacement: f64,
    support: Aabb,
    inside_support: usize,
    total_surface: usize,
    surface_by_level: Vec<usize>,
}

fn field_info(run: &Run, plan: &ClipmapPlan) -> Option<FieldInfo> {
    let mut count = 0usize;
    let mut lipschitz = 0.0_f64;
    let mut max_displacement = 0.0_f64;
    let mut support = Aabb::empty();
    let mut unique: std::collections::HashMap<usize, (usize, usize)> =
        std::collections::HashMap::new();
    for edit in run.before.list.edits() {
        if let Node::Deform { field, .. } = &edit.node {
            count += 1;
            lipschitz = lipschitz.max(field.lipschitz());
            max_displacement = max_displacement.max(field.max_displacement());
            support = support.union(&field.support());
            unique
                .entry(std::sync::Arc::as_ptr(field) as usize)
                .or_insert_with(|| (field.bricks().count(), field.recent().len()));
        }
    }
    if count == 0 {
        return None;
    }
    let total_bricks: usize = unique.values().map(|(bricks, _)| *bricks).sum();
    let max_recent = unique
        .values()
        .map(|(_, recent)| *recent)
        .max()
        .unwrap_or(0);
    println!(
        "  distinct fields {} lattice bricks {} max recent {}",
        unique.len(),
        total_bricks,
        max_recent
    );
    let mut inside_support = 0usize;
    let mut total_surface = 0usize;
    let mut surface_by_level = vec![0usize; plan.levels.len()];
    for (level, planned) in plan.levels.iter().enumerate() {
        for &cell in &planned.brick_cells {
            total_surface += 1;
            surface_by_level[level] += 1;
            let center = planned.domain.brick_aabb(cell).center();
            if support.contains(center) {
                inside_support += 1;
            }
        }
    }
    Some(FieldInfo {
        count,
        lipschitz,
        max_displacement,
        support,
        inside_support,
        total_surface,
        surface_by_level,
    })
}

fn actual_sample_bounds(scene: &Node, brick: &Aabb) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for z in 0..=BRICK_CELLS {
        for y in 0..=BRICK_CELLS {
            for x in 0..=BRICK_CELLS {
                let t = Vec3::new(
                    f64::from(x) / f64::from(BRICK_CELLS),
                    f64::from(y) / f64::from(BRICK_CELLS),
                    f64::from(z) / f64::from(BRICK_CELLS),
                );
                let p = brick.min + (brick.max - brick.min) * t;
                let value = scene.eval(p);
                lo = lo.min(value);
                hi = hi.max(value);
            }
        }
    }
    (lo, hi)
}

fn nearest_surface_cells(
    plan: &ClipmapPlan,
    hit: Vec3,
    targets: &[f64],
    level: usize,
) -> Vec<(u32, f64)> {
    let planned = &plan.levels[level];
    let mut candidates: Vec<(f64, u32)> = planned
        .brick_cells
        .iter()
        .map(|&cell| {
            let center = planned.domain.brick_aabb(cell).center();
            ((center - hit).length(), cell)
        })
        .collect();
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::new();
    for target in targets {
        if candidates.is_empty() {
            break;
        }
        let closest = candidates
            .iter()
            .min_by(|a, b| ((a.0 - target).abs()).total_cmp(&(b.0 - target).abs()))
            .copied()
            .expect("candidate");
        out.push((closest.1, closest.0));
    }
    out
}

struct Measure {
    pending: usize,
    frames: usize,
    plan_ms: f64,
    apply_ms: f64,
    stats: String,
    timings: PlanTimings,
}

fn deformation_support(list: &sdf_core::EditList) -> Option<Aabb> {
    let mut support = Aabb::empty();
    let mut found = false;
    for edit in list.edits() {
        if let Node::Deform { field, .. } = &edit.node {
            support = support.union(&field.support());
            found = true;
        }
    }
    found.then_some(support)
}

fn seed_sample_bounds(
    stream: &mut ClipmapStream,
    run: &Run,
    plan: &ClipmapPlan,
) -> (usize, usize, f64) {
    let started = std::time::Instant::now();
    let Some(support) = deformation_support(&run.before.list) else {
        return (0, 0, 0.0);
    };
    let mut entries = Vec::new();
    let mut candidates = 0usize;
    for (level, planned) in plan.levels.iter().enumerate() {
        let Some(cells) = stream.published_cells(level) else {
            continue;
        };
        for (cell, &slot) in cells.iter().enumerate() {
            if slot >= UNRESOLVED_SLOT {
                continue;
            }
            let brick = planned.domain.brick_aabb(cell as u32);
            if !brick.intersects(&support) {
                continue;
            }
            candidates += 1;
            let Some(generation) = stream.slot_generation(slot) else {
                continue;
            };
            let (lo, hi) = actual_sample_bounds(&run.before.scene, &brick);
            entries.push((slot, generation, lo as f32, hi as f32));
        }
    }
    let applied = stream.apply_sample_bounds(&entries);
    (
        applied,
        candidates,
        started.elapsed().as_secs_f64() * 1000.0,
    )
}

fn measure(run: &Run) -> Measure {
    let camera = camera();
    let forward = (camera.target - camera.eye).normalize();
    let focus = camera.eye + forward * (SCULPT_STREAM_BASE_EXTENT * SCULPT_FOCUS_BIAS);
    let config = ClipmapConfig {
        base_extent: SCULPT_STREAM_BASE_EXTENT,
        levels: SCULPT_STREAM_LEVELS,
        grid: BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::RingRegions(1),
    };
    let clipmap = Clipmap::around(config, focus).expect("clipmap");
    let plan =
        ClipmapPlan::plan(&run.before.scene, clipmap, atlas_capacity(4096)).expect("initial plan");
    // Report the full resident surface and where it lies relative to the
    // deformation carrier; the probe edit's proof only sees the published
    // bounds, so this frames the dirty-cell count printed below.
    if let Some(info) = field_info(run, &plan) {
        println!(
            "  fields {} lip {:.2} disp {:.2} support ({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2}) candidate bricks {} inside-support {} levels {:?}",
            info.count,
            info.lipschitz,
            info.max_displacement,
            info.support.min.x,
            info.support.min.y,
            info.support.min.z,
            info.support.max.x,
            info.support.max.y,
            info.support.max.z,
            info.total_surface,
            info.inside_support,
            info.surface_by_level,
        );
    } else {
        println!(
            "  fields 0 candidate bricks {} levels {:?}",
            plan.levels
                .iter()
                .map(|level| level.brick_cells.len())
                .sum::<usize>(),
            plan.levels
                .iter()
                .map(|level| level.brick_cells.len())
                .collect::<Vec<_>>(),
        );
    }
    let probe = Node::capsule(run.hit, run.hit, 0.12);
    for level in 0..plan.levels.len().min(2) {
        let planned = &plan.levels[level];
        for (cell, dist) in
            nearest_surface_cells(&plan, run.hit, &[0.0, 0.1, 0.25, 0.5, 0.8], level)
        {
            let brick = planned.domain.brick_aabb(cell);
            let active = active_edits(&run.before.list, &run.before.index, &planned.domain, cell);
            let bounds = field_bounds(
                &run.before.list,
                &active,
                &brick,
                run.before.scene.lipschitz(),
            );
            let (sample_lo, sample_hi) = actual_sample_bounds(&run.before.scene, &brick);
            let test = brick.expand(planned.domain.h() * PRUNE_MARGIN_H);
            let edit_lo = probe.interval(&test).lo;
            let margin = 0.06_f64;
            let probe_distance = test.distance_to(&probe.aabb());
            let value_clean = probe_distance > bounds.1 + margin || edit_lo > bounds.1 + margin;
            let sign_clean = bounds.1 < -margin || (bounds.0 > margin && edit_lo > margin);
            println!(
                "  L{level} cell {cell} d {dist:.2} active {} published-range [{:.3},{:.3}] sample-range [{:.3},{:.3}] probe-lo {:.3} probe-distance {:.3} proof-fails {}",
                active.len(),
                bounds.0,
                bounds.1,
                sample_lo,
                sample_hi,
                edit_lo,
                probe_distance,
                !(value_clean || sign_clean),
            );
        }
    }
    let capacity = atlas_capacity(4096);
    let mut stream =
        ClipmapStream::from_plan_with_platform(&plan, capacity, &BENCH).expect("stream");
    stream.set_revision(run.before.clone());
    stream.seed_bounds().expect("seed bounds");
    let (sample_applied, sample_candidates, sample_ms) =
        seed_sample_bounds(&mut stream, run, &plan);
    if sample_candidates > 0 {
        println!(
            "  seeded sample bounds for {sample_applied}/{sample_candidates} support bricks in {:.1} ms",
            sample_ms,
        );
    }
    let stats_before = stream.stats();

    let view = StreamView::new(camera.eye, forward, camera.fov_y, W / H);
    assert!(
        stream.queue_revision(run.after.clone()),
        "queue probe revision"
    );
    let apply_started = std::time::Instant::now();
    stream.maybe_recenter(focus).expect("recenter probe");
    let apply_ms = apply_started.elapsed().as_secs_f64() * 1000.0;
    let pending = stream.pending_bricks();

    let mut frames = 0usize;
    let mut plan_ms = 0.0;
    let mut timings = PlanTimings::default();
    loop {
        if stream.ready_to_publish() {
            break;
        }
        let now = REAL_CLOCK.now();
        let deadline = Some(now + Duration::from_millis(2));
        let started = std::time::Instant::now();
        let batch = stream
            .plan_pending_with_budget(
                &run.after.scene,
                &run.after.list,
                &run.after.index,
                view,
                PlanBudget::EditWork {
                    cells: 8192,
                    deadline,
                },
                Some(&mut timings),
            )
            .expect("plan pending");
        stream.acknowledge(&batch).expect("acknowledge");
        let elapsed = started.elapsed();
        plan_ms += elapsed.as_secs_f64() * 1000.0;
        frames += 1;
        if frames > 100_000 {
            panic!("probe plan did not finish");
        }
    }
    let stats_end = stream.stats();
    let delta = |name: &str, a: u64, b: u64| format!("{name} {}", b.saturating_sub(a));
    let stats = [
        delta("edits", stats_before.edits, stats_end.edits),
        delta(
            "conservative",
            stats_before.conservative,
            stats_end.conservative,
        ),
        delta("batched", stats_before.batched, stats_end.batched),
        delta(
            "dirty",
            stats_before.dirty_edit_cells,
            stats_end.dirty_edit_cells,
        ),
        delta("empty", stats_before.empty, stats_end.empty),
        delta(
            "planner_builds",
            stats_before.planner_builds,
            stats_end.planner_builds,
        ),
        delta(
            "planner_rebinds",
            stats_before.planner_rebinds,
            stats_end.planner_rebinds,
        ),
    ]
    .join(" ");
    Measure {
        pending,
        frames,
        plan_ms,
        apply_ms,
        stats,
        timings,
    }
}

fn report(measure: &Measure) {
    println!(
        "  dirty/pending {}  plan slices {}  plan-time {:.1} ms  proof-apply {:.1} ms",
        measure.pending, measure.frames, measure.plan_ms, measure.apply_ms
    );
    println!(
        "  occupancy {:.1} ms  active-edits {:.1} ms  field-bounds {:.1} ms",
        measure.timings.occupancy.as_secs_f64() * 1000.0,
        measure.timings.active_edits.as_secs_f64() * 1000.0,
        measure.timings.field_bounds.as_secs_f64() * 1000.0,
    );
    println!("  {}", measure.stats);
}

fn main() {
    println!("Sculpt smooth-addition planner benchmark (serial core, 2 ms edit slices)");
    println!("20 smooth primitives; probe is a 12 cm smooth addition at screen centre");
    for (label, grabs) in [("baseline (no Grabs)", 0usize), ("deformed (18 Grabs)", 18)] {
        let run = build(20, grabs);
        println!("\n=== {label} ===");
        println!(
            "  scene Lipschitz {:.2}  probe hit ({:.3}, {:.3}, {:.3})",
            run.field_lipschitz, run.hit.x, run.hit.y, run.hit.z
        );
        let measured = measure(&run);
        report(&measured);
    }
}
