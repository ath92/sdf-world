//! Measures deformation revision processing cost: CPU corpus preparation and
//! GPU bake time per preview/commit revision.
//!
//! Use this to A/B performance changes affecting the deformation pipeline
//! (corpus packing, buffer reuse, WGSL shader optimizations).
//!
//! ```text
//! cargo run --release -p sdf-gpu --example deform_bench
//! SDF_GPU_TIMESTAMPS=1 cargo run --release -p sdf-gpu --example deform_bench
//! ```
//!
//! Environment:
//! - `SDF_DEFORM_FRAMES` — preview revisions to simulate (default 60)
//! - `SDF_DEFORM_RADIUS` — brush radius in metres (default 0.25)
//! - `SDF_DEFORM_WARMUP` — unmeasured revisions at the start (default 10)
//! - `SDF_GPU_TIMESTAMPS` — `1` enables per-pass GPU timestamp spans

use std::time::Instant;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::revision::EditSession;
use sdf_core::{Node, Vec3, Warp};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, GpuContext};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 - 1.0) * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn stats(values: &mut [f64]) -> (f64, f64, f64) {
    values.sort_by(|a, b| a.total_cmp(b));
    (
        percentile(values, 0.50),
        percentile(values, 0.95),
        percentile(values, 0.99),
    )
}

fn main() -> Result<(), String> {
    let frames = env_usize("SDF_DEFORM_FRAMES", 60);
    let warmup = env_usize("SDF_DEFORM_WARMUP", 10);
    let radius = env_f64("SDF_DEFORM_RADIUS", 0.25);
    let width = env_usize("SDF_DEFORM_WIDTH", 1280);
    let height = env_usize("SDF_DEFORM_HEIGHT", 720);

    let ctx = GpuContext::new().map_err(|e| format!("GPU context: {e}"))?;
    println!("=== Deformation revision benchmark ===");
    println!("backend: {:?}", ctx.adapter_info().backend);
    println!("radius: {radius:.2}m · frames: {frames} · warmup: {warmup} · {width}x{height}");

    // Simple scene: plain sphere (matches the user's laggy case)
    let base = Node::sphere(1.0);
    let mut session = EditSession::new(base.clone()).expect("session");
    let base_list = session.composed_list();
    let initial_revision = session.freeze();

    let eye = Vec3::new(0.0, 0.5, 4.0);
    let target = Vec3::ZERO;

    let config = ClipmapConfig {
        base_extent: 4.0,
        levels: 4,
        grid: sdf_core::brickmap::BRICK_GRID,
        focus_bias: 0.0,
        coverage: Coverage::RingRegions(1),
    };
    let clipmap = Clipmap::around(config, target).map_err(|e| format!("clipmap: {e}"))?;
    let plan = ClipmapPlan::plan(&initial_revision.scene, clipmap, atlas_capacity(512))
        .map_err(|e| format!("plan: {e}"))?;

    let render_config = ClipmapRenderConfig {
        width: width as u32,
        height: height as u32,
        atlas_side: 512,
        step_scale: 1.0,
        normals: sdf_gpu::ClipmapNormalSource::default(),
    };
    let mut renderer = ClipmapRenderer::new_streaming_list(
        ctx.device(),
        ctx.queue(),
        &base_list,
        plan,
        render_config,
    )?;

    // Warm up: build initial coverage
    let direction = (target - eye).normalize_or_zero();
    for _ in 0..30 {
        let step = renderer
            .stream_step(
                &initial_revision.scene,
                eye,
                direction,
                45.0_f64.to_radians(),
                4096,
            )
            .map_err(|e| format!("warmup stream step: {e}"))?;
        if let Some(failed) = &step.failed {
            return Err(format!("warmup failed: {failed}"));
        }
        if step.published.is_some() {
            break;
        }
    }
    // Drain any remaining pending work
    for _ in 0..120 {
        let step = renderer
            .stream_step(
                &initial_revision.scene,
                eye,
                direction,
                45.0_f64.to_radians(),
                4096,
            )
            .map_err(|e| format!("drain stream step: {e}"))?;
        if step.published.is_some() && step.baked == 0 {
            break;
        }
    }
    println!(
        "warmup complete · persistent_bytes: {}",
        renderer.stats().persistent_bytes
    );

    // Simulate a deformation drag: each frame issues a new preview revision.
    // The grab is centered on the sphere SURFACE (z=1.0) so the deformation
    // support overlaps resident surface bricks.
    let delta = Vec3::new(0.01, 0.005, 0.0);
    let surface_centre = Vec3::new(0.0, 0.0, 1.0);
    let mut deform_state = session.deformation();

    let mut corpus_cpu_times: Vec<f64> = Vec::with_capacity(frames);
    let mut step_cpu_times: Vec<f64> = Vec::with_capacity(frames);
    let mut bake_gpu_times: Vec<f64> = Vec::with_capacity(frames);
    let mut total_step_times: Vec<f64> = Vec::with_capacity(frames);
    let mut baked_bricks: Vec<usize> = Vec::with_capacity(frames);

    for frame in 0..(frames + warmup) {
        let measured = frame >= warmup;

        // Issue a new deformation preview (new Arc<DeformField> each time)
        let offset = Vec3::new((frame as f64) * 0.003, 0.0, 0.0);
        let warp = Warp::grab(surface_centre + offset, radius, delta).expect("warp");
        deform_state = deform_state.preview(warp);

        let prep_start = Instant::now();
        session.set_deformation(deform_state.clone());
        let revision = session.freeze();
        let prep_cpu_ms = prep_start.elapsed().as_secs_f64() * 1000.0;

        renderer.queue_revision(revision.clone());

        // Run stream steps until this revision publishes
        let step_start = Instant::now();
        let mut step_bake_ms = 0.0f64;
        let mut step_baked = 0usize;
        let mut published = false;
        for _ in 0..600 {
            let step = renderer
                .stream_step(&revision.scene, eye, direction, 45.0_f64.to_radians(), 4096)
                .map_err(|e| format!("stream step: {e}"))?;
            if let Some(failed) = &step.failed {
                return Err(format!("frame {frame} failed: {failed}"));
            }
            step_bake_ms += step.bake_ms;
            step_baked += step.baked;
            if step
                .published
                .as_ref()
                .is_some_and(|p| p.revision == revision.number)
            {
                published = true;
                break;
            }
        }
        let total_step_ms = step_start.elapsed().as_secs_f64() * 1000.0;

        if !published {
            eprintln!("frame {frame}: revision never published");
        }

        if measured {
            corpus_cpu_times.push(prep_cpu_ms);
            step_cpu_times.push(total_step_ms - step_bake_ms);
            bake_gpu_times.push(step_bake_ms);
            total_step_times.push(total_step_ms);
            baked_bricks.push(step_baked);
        }
    }

    // Report
    let (cpu_p50, cpu_p95, cpu_p99) = stats(&mut corpus_cpu_times);
    let (step_p50, step_p95, step_p99) = stats(&mut step_cpu_times);
    let (bake_p50, bake_p95, bake_p99) = stats(&mut bake_gpu_times);
    let (total_p50, total_p95, total_p99) = stats(&mut total_step_times);
    let avg_baked = baked_bricks.iter().sum::<usize>() as f64 / baked_bricks.len().max(1) as f64;

    println!();
    println!("=== Results ({} measured revisions) ===", frames);
    println!("corpus prep CPU:  p50 {cpu_p50:.3} ms · p95 {cpu_p95:.3} ms · p99 {cpu_p99:.3} ms");
    println!(
        "stream step CPU:  p50 {step_p50:.3} ms · p95 {step_p95:.3} ms · p99 {step_p99:.3} ms"
    );
    println!(
        "GPU bake:         p50 {bake_p50:.3} ms · p95 {bake_p95:.3} ms · p99 {bake_p99:.3} ms"
    );
    println!(
        "total step:       p50 {total_p50:.3} ms · p95 {total_p95:.3} ms · p99 {total_p99:.3} ms"
    );
    println!("avg bricks baked: {avg_baked:.1}");
    println!("persistent_bytes: {}", renderer.stats().persistent_bytes);

    // GPU timestamp spans if enabled
    if std::env::var_os("SDF_GPU_TIMESTAMPS").is_some() {
        let spans = renderer.poll_gpu_spans();
        if !spans.is_empty() {
            println!();
            println!("=== GPU timestamp spans (last {} polls) ===", spans.len());
            let mut bake_spans: Vec<f64> = Vec::new();
            for span in &spans {
                let ms = span.duration_ns as f64 / 1_000_000.0;
                if matches!(span.kind, sdf_gpu::GpuSpanKind::Bake { .. }) {
                    bake_spans.push(ms);
                }
            }
            if !bake_spans.is_empty() {
                let (p50, p95, p99) = stats(&mut bake_spans);
                println!(
                    "GPU bake spans: p50 {p50:.3} ms · p95 {p95:.3} ms · p99 {p99:.3} ms · count {}",
                    bake_spans.len()
                );
            }
        }
    }

    Ok(())
}
