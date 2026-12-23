//! Opt-in browser timings. All timestamps share the User Timing clock.

use js_sys::{Object, Reflect};
use sdf_core::{Camera, brickmap::EMPTY_SLOT, clipmap_stream::UNRESOLVED_SLOT};
use sdf_gpu::{ClipmapRenderer, GpuSpanKind, StreamStep};
use wasm_bindgen::prelude::*;
use web_sys::Performance;

use crate::input::query_param;

#[wasm_bindgen(inline_js = r#"
const capacity = 4096;
const samples = new Array(capacity);
const pendingEdits = new Map();
let cursor = 0;

export function install() {
    window.__sdfPerf = {
        snapshot() {
            const count = Math.min(cursor, capacity);
            return Array.from({ length: count }, (_, i) =>
                samples[(cursor - count + i) % capacity]);
        },
        clear() {
            cursor = 0;
            samples.fill(undefined);
            pendingEdits.clear();
        },
    };
}

export function stamp(revision, start) {
    pendingEdits.get(revision)?.stamps.push(start);
}

export function record(kind, start, end, detail) {
    if (kind === 'build') pendingEdits.clear();
    if ((kind === 'edit-enqueue' || kind === 'undo-enqueue' || kind === 'redo-enqueue') && detail.accepted) {
        pendingEdits.set(detail.revision, {
            start, end, input: detail.inputStart, undo: kind === 'undo-enqueue', stamps: [],
        });
        if (pendingEdits.size > 64) pendingEdits.delete(pendingEdits.keys().next().value);
    }
    if (kind === 'edit-admit') {
        const active = pendingEdits.get(detail.revision);
        if (active) active.admitted ??= start;
    } else if (kind === 'stream') {
        const active = pendingEdits.get(detail.activeEdit);
        if (active) active.admitted ??= start;
        const published = detail.publishedEdit && pendingEdits.get(detail.revision);
        if (published) published.published = end;
    }

    const name = 'sdf.' + kind;
    samples[cursor++ % capacity] = { ...detail, kind, start, end, ms: end - start };
    performance.measure(name, { start, end });
    performance.clearMeasures(name);

    if (kind === 'present-submit') {
        if (!pendingEdits.size) return;
        // Backpressure can skip an individual published revision. A later
        // frame still includes its ordered stamps unless an undo intervened.
        let lastUndo = -1;
        for (const [revision, edit] of pendingEdits) {
            if (revision > detail.revision) break;
            if (edit.undo && edit.published !== undefined) lastUndo = revision;
        }
        for (const [revision, edit] of pendingEdits) {
            if (revision > detail.revision) break;
            pendingEdits.delete(revision);
            if (edit.published === undefined || revision < lastUndo) continue;
            const frame = { ...detail, revision, submittedRevision: detail.revision };
            const hasInput = edit.input >= 0 && edit.input <= edit.start;
            record('edit-to-submit', hasInput ? edit.input : edit.start, end, {
                ...frame,
                fromPointer: Number(hasInput),
                queuedToSubmitMs: end - edit.end,
                queueToAdmissionMs: edit.admitted === undefined ? -1 : edit.admitted - edit.end,
                admissionToPublishMs: edit.published === undefined || edit.admitted === undefined
                    ? -1 : edit.published - edit.admitted,
                publishToSubmitMs: edit.published === undefined ? -1 : end - edit.published,
                stamps: edit.stamps.length,
            });
            for (const start of edit.stamps) {
                record('stamp-to-submit', start, end, {
                    ...frame,
                    batchSize: edit.stamps.length,
                    sampleToEnqueueMs: edit.end - start,
                });
            }
        }
    }
}
"#)]
extern "C" {
    fn install();
    fn record(kind: &str, start: f64, end: f64, detail: &Object);
    #[wasm_bindgen(js_name = stamp)]
    fn record_stamp(revision: f64, start: f64);
}

pub(crate) struct Perf {
    clock: Performance,
    pub tick_ms: Option<i32>,
    pub edit_plan_ms: Option<f64>,
    pub camera_plan_ms: Option<f64>,
    probe_camera: bool,
    pub last_frame_end: Option<f64>,
}

impl Perf {
    pub fn gpu_requested() -> bool {
        query_param("perf").as_deref() == Some("1")
            && query_param("perf_gpu").as_deref() == Some("1")
    }

    pub fn gpu_spans(&self, renderer: &ClipmapRenderer) {
        let now = self.now();
        for span in renderer.poll_gpu_spans() {
            let (kind, level) = match span.kind {
                GpuSpanKind::Trace => ("gpu-trace", -1.0),
                GpuSpanKind::Bake { level } => ("gpu-stream-bake", f64::from(level)),
                GpuSpanKind::BakeCopies { level } => ("gpu-stream-copy", f64::from(level)),
                GpuSpanKind::DetailBake => ("gpu-detail-bake", -1.0),
                _ => continue,
            };
            self.span(
                kind,
                now,
                now,
                &[
                    ("frame", span.frame as f64),
                    ("level", level),
                    ("jobs", f64::from(span.jobs)),
                    ("gpuMs", span.duration_ns as f64 / 1_000_000.0),
                ],
            );
        }
    }

    pub fn from_query() -> Option<Self> {
        if query_param("perf").as_deref() != Some("1") {
            return None;
        }
        let clock = web_sys::window()?.performance()?;
        install();
        Some(Self {
            clock,
            tick_ms: query_param("perf_tick_ms")
                .and_then(|value| value.parse().ok())
                .filter(|value| (0..=100).contains(value)),
            edit_plan_ms: plan_budget("perf_edit_ms"),
            camera_plan_ms: plan_budget("perf_camera_ms"),
            probe_camera: query_param("perf_camera_probe").as_deref() == Some("1"),
            last_frame_end: None,
        })
    }

    pub fn now(&self) -> f64 {
        self.clock.now()
    }

    pub fn stamp(&self, revision: u64, start: f64) {
        record_stamp(revision as f64, start);
    }

    pub fn span(&self, kind: &str, start: f64, end: f64, fields: &[(&str, f64)]) {
        let detail = Object::new();
        for &(key, value) in fields {
            let _ = Reflect::set(&detail, &JsValue::from_str(key), &JsValue::from_f64(value));
        }
        record(kind, start, end, &detail);
    }

    pub fn frame(&mut self, start: f64, frame: u64, presented: bool, delay_ms: i32) {
        let end = self.now();
        self.span(
            "frame",
            start,
            end,
            &[
                ("frame", frame as f64),
                ("presented", f64::from(presented)),
                (
                    "timerGapMs",
                    self.last_frame_end.map_or(0.0, |last| start - last),
                ),
                ("timerDelayMs", f64::from(delay_ms)),
            ],
        );
        self.last_frame_end = Some(self.now());
    }

    /// Sample the published L0 pointer grid in the near view frustum.
    pub fn camera_coverage(
        &self,
        timestamp: f64,
        frame: u64,
        camera: &Camera,
        aspect: f64,
        renderer: &ClipmapRenderer,
    ) {
        if !self.probe_camera {
            return;
        }
        let Some(stream) = renderer.stream() else {
            return;
        };
        let Some((level, cells)) = stream.clipmap().level(0).zip(stream.published_cells(0)) else {
            return;
        };
        let mut fine_empty = 0;
        let mut fine_surface = 0;
        let mut fine_unresolved = 0;
        for u in [0.25, 0.5, 0.75] {
            for v in [0.25, 0.5, 0.75] {
                let ray = camera.ray(u, v, aspect);
                for depth in [0.125, 0.25, 0.375] {
                    match level
                        .brick_coords(ray.at(level.extent() * depth))
                        .map(|coords| cells[level.brick_index(coords) as usize])
                    {
                        Some(EMPTY_SLOT) => fine_empty += 1,
                        Some(UNRESOLVED_SLOT) => fine_unresolved += 1,
                        Some(_) => fine_surface += 1,
                        None => {}
                    }
                }
            }
        }
        self.span(
            "camera-coverage",
            timestamp,
            timestamp,
            &[
                ("frame", frame as f64),
                ("eyeX", camera.eye.x),
                ("eyeY", camera.eye.y),
                ("eyeZ", camera.eye.z),
                (
                    "focusLagM",
                    (camera.eye - stream.clipmap().focus()).length(),
                ),
                ("nearViewFineSamples", f64::from(fine_empty + fine_surface)),
                ("nearViewFineEmpty", f64::from(fine_empty)),
                ("nearViewFineSurface", f64::from(fine_surface)),
                ("nearViewFineUnresolved", f64::from(fine_unresolved)),
                (
                    "nearViewOutsideFine",
                    f64::from(27 - fine_empty - fine_surface - fine_unresolved),
                ),
                ("nearViewSamples", 27.0),
            ],
        );
    }

    pub fn edit(
        &self,
        kind: &str,
        start: f64,
        input: Option<f64>,
        revision: u64,
        accepted: bool,
        queue_ms: f64,
    ) {
        let end = self.now();
        self.span(
            kind,
            start,
            end,
            &[
                ("revision", revision as f64),
                ("accepted", f64::from(accepted)),
                ("queueMs", queue_ms),
                ("inputStart", input.unwrap_or(-1.0)),
            ],
        );
    }

    pub fn stream_step(
        &self,
        start: f64,
        frame: u64,
        work_budget: usize,
        renderer: &ClipmapRenderer,
        result: &Result<StreamStep, String>,
        between_frames: bool,
    ) {
        let end = self.now();
        let Ok(step) = result else {
            self.span(
                "stream-error",
                start,
                end,
                &[
                    ("frame", frame as f64),
                    ("betweenFrames", f64::from(between_frames)),
                ],
            );
            return;
        };
        let published = step.published.as_ref();
        self.span(
            "stream",
            start,
            end,
            &[
                ("frame", frame as f64),
                ("betweenFrames", f64::from(between_frames)),
                ("workBudget", work_budget as f64),
                ("recenterMs", step.recenter_ms),
                ("corpusMs", step.corpus_ms),
                ("planMs", step.plan_ms),
                ("planBudgetMs", step.plan_budget_ms),
                ("planCalls", step.plan_calls as f64),
                ("planCellsResolved", step.plan_cells_resolved as f64),
                ("planDeadlineReached", f64::from(step.plan_deadline_reached)),
                ("bakeSubmitMs", step.bake_ms),
                ("detailMs", step.detail_ms),
                ("detailPrepareMs", step.detail_prepare_ms),
                ("detailSubmitMs", step.detail_bake_ms),
                ("detailBaked", step.detail_baked as f64),
                ("detailRemaining", step.detail_remaining as f64),
                ("publishMs", step.publish_ms),
                ("baked", step.baked as f64),
                (
                    "bakeRefs",
                    step.bake_levels
                        .iter()
                        .map(|l| l.active_refs)
                        .sum::<usize>() as f64,
                ),
                (
                    "reusedRefs",
                    step.bake_levels
                        .iter()
                        .map(|l| l.reused_refs)
                        .sum::<usize>() as f64,
                ),
                (
                    "partialBricks",
                    step.bake_levels
                        .iter()
                        .map(|l| l.partial_bricks)
                        .sum::<usize>() as f64,
                ),
                ("pending", step.pending as f64),
                ("atlasInUse", step.atlas_in_use as f64),
                (
                    "fineBricks",
                    renderer
                        .stream()
                        .map_or(0.0, |s| s.resident_count(0) as f64),
                ),
                (
                    "geometricDeferred",
                    renderer
                        .stream()
                        .and_then(|stream| stream.deferred_geometric_regions())
                        .map_or(-1.0, |count| count as f64),
                ),
                ("cameraPending", f64::from(step.camera_pending)),
                ("cameraRetargets", step.stream.camera_retargets as f64),
                (
                    "cameraYieldsForEdits",
                    step.stream.camera_yields_for_edits as f64,
                ),
                (
                    "cameraRetainedBricks",
                    step.stream.camera_retained_bricks as f64,
                ),
                ("regionPublications", step.stream.region_publications as f64),
                (
                    "editRegionPublications",
                    step.stream.edit_region_publications as f64,
                ),
                ("progressiveEdits", step.stream.progressive_edits as f64),
                ("deferredEditCells", step.stream.deferred_edit_cells as f64),
                ("focusLagM", step.focus_lag),
                (
                    "requestedFocusLagM",
                    renderer.stream().map_or(0.0, |stream| {
                        (step.requested_focus - stream.clipmap().focus()).length()
                    }),
                ),
                ("started", f64::from(step.started.is_some())),
                ("published", f64::from(published.is_some())),
                (
                    "publishedRegionLevel",
                    published
                        .and_then(|p| p.regions.as_ref())
                        .map_or(-1.0, |region| f64::from(region.level)),
                ),
                (
                    "movedLevels",
                    step.started
                        .map_or(0.0, |started| f64::from(started.level_moves)),
                ),
                (
                    "publishedEdit",
                    f64::from(published.is_some_and(|p| p.edited)),
                ),
                (
                    "publishedUploadBytes",
                    published.map_or(0, |p| p.upload_bytes) as f64,
                ),
                ("revision", step.revision as f64),
                (
                    "activeEdit",
                    step.active_edit_revision
                        .map_or(-1.0, |revision| revision as f64),
                ),
                ("queuedRevisions", step.queued_revisions as f64),
                ("classifierWaiting", f64::from(step.classifier_waiting)),
                (
                    "sampleBounds",
                    renderer
                        .stream()
                        .map_or(0, |stream| stream.sample_bounds_count())
                        as f64,
                ),
                (
                    "classifierCandidates",
                    step.classifier_submitted.map_or(0, |s| s.candidates) as f64,
                ),
                (
                    "classifierObservedMs",
                    step.classifier_completed.map_or(-1.0, |c| {
                        c.observed_at
                            .duration_since(c.submission.submitted_at)
                            .as_secs_f64()
                            * 1000.0
                    }),
                ),
                ("failed", f64::from(step.failed.is_some())),
            ],
        );
        if let Some(plan) = step.plan_timings {
            self.span(
                "stream-plan-breakdown",
                start,
                end,
                &[
                    ("frame", frame as f64),
                    ("betweenFrames", f64::from(between_frames)),
                    ("occupancyMs", plan.occupancy.as_secs_f64() * 1000.0),
                    ("activeEditsMs", plan.active_edits.as_secs_f64() * 1000.0),
                    ("fieldBoundsMs", plan.field_bounds.as_secs_f64() * 1000.0),
                ],
            );
        }
    }
}

fn plan_budget(key: &str) -> Option<f64> {
    query_param(key)
        .and_then(|value| value.parse().ok())
        .filter(|value| (0.1..=100.0).contains(value))
}
