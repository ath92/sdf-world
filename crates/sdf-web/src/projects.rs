//! The browser owns storage and names. The viewer owns the published model,
//! studio backdrop, camera and symmetry settings.
use super::*;
use sdf_core::{Quat, model::Model, sculpt_document};

#[wasm_bindgen]
pub struct Workspace(pub(super) Rc<RefCell<App>>);

#[derive(Default)]
pub(super) struct ProjectState {
    pub model: Option<Model>,
    pub model_mode: bool,
    pub local: local_sculpt::LocalState,
    /// Rollback point until the new generated prefix is published.
    pub pending_base: Option<PendingBase>,
    /// Latest unrendered pointer sample. Dragging never mutates the document.
    pub drag: Option<ModelDrag>,
    pub resolution: preview_pacing::ModelResolution,
    /// Committed source while the renderer displays an uncommitted proposal.
    pub preview: Option<Model>,
    pub changes: u32,
    pub model_changes: u32,
    pub background: Option<u32>,
    pub thumbnail: Option<js_sys::Function>,
}

pub(super) struct PendingBase {
    queued: RevisionRef,
    // Hit testing follows the latest accepted pose, even before the
    // renderer publishes it. Display bounds include every pending move.
    pub accepted: Option<(RevisionRef, Aabb)>,
    // Only the delta *after* the queued revision needs a second bake.
    // None means recompute from the complete changed operand.
    next_region: Option<Aabb>,
    pub before: Model,
    pub previous: EditSession,
    /// If another release overtakes the worker, save its in-flight source.
    /// The project and history continue to track every accepted gesture.
    in_flight: Option<(Model, EditSession)>,
    selection: Option<PendingSelection>,
}

// Translation and rotation are absolute in the source. Scale is baked into
// dimensions, so keep its cumulative ratio against each atlas explicitly.
struct PendingSelection {
    id: String,
    queued_scale: f64,
    latest_scale: f64,
}

impl PendingBase {
    pub(super) fn rebuild_preview(
        &self,
        renderer: &ClipmapRenderer,
        model: &Model,
        revision: sdf_core::RevisionRef,
    ) -> Option<sdf_gpu::CommittedPreview> {
        // A newer accepted release may have overtaken the failed revision.
        // Reconstruct from the document, never a transient drag sample.
        let selection = self.selection.as_ref()?;
        renderer.committed_pose(&selection.id, selection.pose(model, 1.)?, revision)
    }
}

impl PendingSelection {
    fn pose(&self, model: &Model, factor: f64) -> Option<Vec<sdf_core::Mat4>> {
        model.part_poses(&self.id, 0, None, None, self.latest_scale * factor)
    }
}

#[derive(Default)]
pub(super) struct ModelDrag {
    pub moving_until: Option<Instant>,
    pub pending: Option<(ModelSample, f64)>,
    // Keep the most recent pose even if the user stops moving while we bake.
    pub when_ready: Option<(ModelSample, f64)>,
}

pub(super) enum ModelSample {
    Source(String),
    Pose(String, Vec<sdf_core::Mat4>),
}

impl ProjectState {
    pub fn model_edited(&mut self) {
        self.changes += 1;
        self.model_changes += 1;
    }
}

pub(super) struct Opening {
    pub model: Option<Model>,
    pub list: Option<EditList>,
    pub view: Option<(OrbitCamera, symmetry::Settings)>,
    pub background: Option<u32>,
}

pub(super) fn default_background(scene: SceneId) -> Option<u32> {
    match scene.label() {
        "sculpt_portrait" => Some(0xc5d9cf),
        "sculpt_rover" => Some(0xf6d9bb),
        "sculpt_snow_cone" => Some(0xc7d2e5),
        _ => None,
    }
}

fn read_view(v: &[f64]) -> Result<(OrbitCamera, symmetry::Settings), String> {
    if v.len() != 17
        || !v.iter().all(|n| n.is_finite() && n.abs() <= 1e6)
        || v[4].abs() > 1.571
        || !(0.02..=2000.0).contains(&v[5])
        || !(0.01..std::f64::consts::PI).contains(&v[6])
    {
        return Err("Invalid project camera".into());
    }
    let orientation = Quat::from_xyzw(v[7], v[8], v[9], v[10]);
    if !orientation.is_normalized() {
        return Err("Invalid camera rotation".into());
    }
    let camera = OrbitCamera {
        target: Vec3::new(v[0], v[1], v[2]),
        yaw: v[3],
        pitch: v[4],
        distance: v[5],
        fov_y: v[6],
        orientation,
    };
    Ok((camera, symmetry::Settings::restore(&v[11..])?))
}

impl App {
    pub(super) fn stop_model_drag(&mut self) {
        if self.project.drag.take().is_some() {
            if let Some(renderer) = &mut self.renderer {
                renderer.clear_sculpt_volume();
            }
            self.sculpt_trace = None;
        }
    }

    /// Consume at most one sample when the GPU has room for a frame. Both
    /// poses are relative to the published source, never the prior preview.
    pub(super) fn render_model_drag(&mut self) {
        let Some((source, timestamp)) = self.project.drag.as_mut().and_then(|d| d.pending.take())
        else {
            return;
        };
        let start = self.perf.as_ref().map(Perf::now);
        let cached = matches!(source, ModelSample::Pose(..));
        let result = match source {
            ModelSample::Source(json) => self.try_model_drag(&json, false),
            ModelSample::Pose(id, pose) => {
                if self
                    .renderer
                    .as_mut()
                    .is_some_and(|r| r.set_selection_pose(&id, pose))
                {
                    Ok(0)
                } else {
                    Err("Selection changed during transform".to_owned())
                }
            }
        };
        let side = match result {
            Ok(side) => side,
            Err(reason) => {
                self.status = reason;
                self.stop_model_drag();
                return;
            }
        };
        // Deformed poses can be expensive to trace. Let the same GPU
        // pressure signal as navigation pace rays while the pose moves.
        if side == 0
            && self
                .renderer
                .as_ref()
                .and_then(|r| r.published_revision())
                .is_some_and(|r| r.list.has_deformation())
        {
            if let Some(drag) = self.project.drag.as_mut() {
                drag.moving_until = Some(Instant::now() + TURN_QUALITY_HOLD);
            }
        }
        self.sculpt_trace = None;
        if let (Some(perf), Some(start)) = (&self.perf, start) {
            perf.span(
                "model-preview",
                start,
                perf.now(),
                &[
                    ("input", timestamp),
                    ("gridSide", f64::from(side)),
                    ("cached", f64::from(cached)),
                    ("budget", f64::from(self.project.resolution.budget())),
                    ("frame", (self.frame_count + 1) as f64),
                ],
            );
        }
    }

    fn try_model_drag(&mut self, source: &str, released: bool) -> Result<u32, String> {
        let before = self.project.model.as_ref().ok_or("No model")?;
        let after = Model::from_json(source)?;
        let renderer = self.renderer.as_mut().ok_or("No renderer")?;
        let old = renderer.published_revision().ok_or("No published model")?;
        let next = sculpt_document::rebase(before, &old.list, &after)?;
        let mut region = Aabb::empty();
        if old.list.len() != next.len() {
            return Err("A transform cannot change the root count".into());
        }
        for (a, b) in old
            .list
            .edits()
            .iter()
            .zip(next.edits())
            .take(before.part_ids().count())
        {
            if a.node != b.node || a.op != b.op {
                // A moving intersection may expose surfaces anywhere in the prefix.
                if matches!(a.op, EditOp::Intersect | EditOp::SmoothIntersect { .. }) {
                    region = old.list.aabb().union(&next.aabb());
                    break;
                }
                region = region.union(&a.aabb).union(&b.aabb);
            }
        }
        if region.is_empty() {
            renderer.clear_sculpt_volume();
            return Ok(0);
        }
        let preview = if after.has_local_sculpt() {
            ClipmapRenderer::preview_part_region
        } else {
            ClipmapRenderer::preview_model_region
        };
        preview(
            renderer,
            &next,
            region.expand(next.max_blend_radius()),
            self.camera.to_camera(),
            if released && after.has_local_sculpt() {
                ModelPreviewQuality::Progressive
            } else {
                ModelPreviewQuality::Interactive(self.project.resolution.budget())
            },
        )
    }

    pub(super) fn replace_shape(&mut self, next: Model) -> Result<Model, String> {
        self.install_shape(next, self.project.preview.is_none(), None, None)
    }

    pub(super) fn sync_model_publication(&mut self) {
        let Some(pending) = &self.project.pending_base else {
            return;
        };
        if !self
            .renderer
            .as_ref()
            .is_some_and(|r| r.revision_number() >= pending.queued.number)
        {
            return;
        }
        let pending = self.project.pending_base.take().unwrap();
        if let Some((model, session)) = pending.in_flight {
            // Recompute the delta from the newly published pose directly to
            // the latest release, skipping intermediate bakes but no history.
            let latest = self.project.model.replace(model).unwrap();
            self.session = Some(session);
            let selection = pending
                .selection
                .as_ref()
                .map(|s| (s.id.as_str(), s.latest_scale / s.queued_scale));
            if let Err(reason) = self.install_shape(latest, true, selection, pending.next_region) {
                self.status = reason;
                self.project.model_edited();
            }
        }
    }

    pub(super) fn install_shape(
        &mut self,
        next: Model,
        stream: bool,
        selection: Option<(&str, f64)>,
        brush_region: Option<Aabb>,
    ) -> Result<Model, String> {
        // A released sculpt refines behind the visible patch. A new
        // gesture can replace it before the last slice completes.
        let release_quality = if next.has_local_sculpt() {
            ModelPreviewQuality::Progressive
        } else {
            ModelPreviewQuality::Interactive(self.project.resolution.budget())
        };
        let old = self.project.model.clone().ok_or("No parametric model")?;
        let session = self.session.as_ref().ok_or("No active session")?;
        let base = sculpt_document::rebase(&old, session.base_list(), &next)?;
        let mut staged = session.rebased_region(base, brush_region);
        let revision = staged.freeze();
        if stream
            && self.project.pending_base.is_some()
            && old.part_ids().count() == next.part_ids().count()
        {
            let cached = self
                .project
                .pending_base
                .as_ref()
                .and_then(|p| p.selection.as_ref())
                .zip(selection)
                .is_some_and(|(active, (id, factor))| {
                    active.id == id
                        && active.pose(&next, factor).is_some_and(|pose| {
                            self.renderer
                                .as_mut()
                                .is_some_and(|r| r.set_selection_pose(id, pose))
                        })
                });
            let pending = self.project.pending_base.as_ref().unwrap();
            let delta = match revision.changes.as_slice() {
                [change] if change.kind == sdf_core::ChangeKind::Base => change
                    .old_aabb
                    .zip(change.new_aabb)
                    .map(|(a, b)| a.union(&b)),
                _ => None,
            };
            let accepted = pending
                .accepted
                .as_ref()
                .zip(brush_region.or(delta))
                .map(|((_, previous), region)| (revision.clone(), previous.union(&region)));
            let next_region = if pending.in_flight.is_some() {
                pending
                    .next_region
                    .zip(brush_region)
                    .map(|(a, b)| a.union(&b))
            } else {
                brush_region
            };
            if let Some((_, area)) = accepted.as_ref().filter(|_| brush_region.is_some()) {
                let renderer = self.renderer.as_mut().ok_or("No renderer")?;
                renderer.preview_part_region(
                    &revision.list,
                    *area,
                    self.camera.to_camera(),
                    release_quality,
                )?;
                // This display covers the first publication too. The next
                // install immediately rebinds it to the latest revision.
                renderer.retain_sculpt_volume_for_commit(pending.queued.clone());
            } else if !cached {
                self.try_model_drag(&next.to_json(), true)?;
                if let Some(renderer) = &mut self.renderer {
                    renderer.cancel_selection_handoff();
                }
            }
            let previous = self.session.replace(staged).unwrap();
            let pending = self.project.pending_base.as_mut().unwrap();
            pending.accepted = accepted;
            pending.next_region = next_region;
            if cached {
                pending.selection.as_mut().unwrap().latest_scale *= selection.unwrap().1;
            } else {
                pending.selection = None;
            }
            pending
                .in_flight
                .get_or_insert_with(|| (old.clone(), previous));
            self.project.model = Some(next);
            self.sculpt_trace = None;
            return Ok(old);
        }
        // A transform keeps the cache, atlas, pipelines and view. Display the
        // exact release pose in the temporary volume until publication.
        if stream
            && self.sculpt_capture_ready()
            && self.project.pending_base.is_none()
            && matches!(revision.changes.as_slice(), [c] if c.kind == sdf_core::ChangeKind::Base)
        {
            let change = revision.changes[0];
            let bounds = brush_region
                .unwrap_or_else(|| change.old_aabb.unwrap().union(&change.new_aabb.unwrap()));
            let renderer = self.renderer.as_mut().ok_or("No renderer")?;
            let cached = selection.is_some_and(|(id, scale)| {
                next.part_poses(id, 0, None, None, scale)
                    .is_some_and(|pose| renderer.set_selection_pose(id, pose))
            });
            let preview = if brush_region.is_some() || next.has_local_sculpt() {
                ClipmapRenderer::preview_part_region
            } else {
                ClipmapRenderer::preview_model_region
            };
            if (cached
                || preview(
                    renderer,
                    &revision.list,
                    bounds,
                    self.camera.to_camera(),
                    release_quality,
                )
                .is_ok())
                && renderer.queue_revision(revision.clone())
            {
                if brush_region.is_some() || renderer.model_patch_bounds().is_some() {
                    renderer.retain_sculpt_volume_for_commit(revision.clone());
                }
                let previous = self.session.replace(staged).unwrap();
                let selection = selection.filter(|_| cached).map(|(id, scale)| {
                    renderer.begin_selection_handoff(revision.clone(), scale == 1.);
                    PendingSelection {
                        id: id.to_owned(),
                        queued_scale: scale,
                        latest_scale: scale,
                    }
                });
                self.project.pending_base = Some(PendingBase {
                    selection,
                    queued: revision.clone(),
                    accepted: Some((revision.clone(), bounds)),
                    next_region: None,
                    before: old.clone(),
                    previous,
                    in_flight: None,
                });
                self.scene_field = Some(revision.scene.clone());
                self.bounds = revision.scene.aabb();
                self.sculpt_trace = None;
                self.restart_edit_worker(self.scene, Some(next.to_json()), next.part_ids().count());
                self.project.model = Some(next);
                return Ok(old);
            }
            renderer.clear_sculpt_volume();
        }
        // Structural changes and review transactions use a full rebuild.
        // Leave the active session untouched if validation or GPU setup fails.
        self.build_scene(true, None, Some((next, revision)))?;
        self.session = Some(staged);
        Ok(old)
    }

    fn commit_shape(&mut self, before: Model) {
        self.sculpt_strokes.push(SculptStroke::Model(before));
        self.sculpt_redo.clear();
        self.project.model_edited();
    }
}

impl Workspace {
    fn build(&self, opening: Option<Opening>) -> Result<(), JsValue> {
        let mut app = self.0.borrow_mut();
        let first = !app.built;
        if first {
            let walking = app.input.borrow().walking();
            app.player = walking.then(PlayerPhysics::default);
        }
        app.rebuild_project(false, opening)?;
        app.project.local = Default::default();
        if first {
            let handlers = input::install(
                app.canvas,
                &app.hud.start_button,
                app.input.clone(),
                app.hud.brush_cursor.clone(),
            );
            Box::leak(Box::new(handlers));
            drop(app);
            start_loop(self.0.clone());
        }
        Ok(())
    }
}

#[wasm_bindgen]
impl Workspace {
    /// Open the URL scene, or an unsaved Clay Sphere on chooser dismissal.
    pub fn open_default(&self) -> Result<(), JsValue> {
        self.build(None)
    }

    pub fn scene(&self) -> String {
        self.0.borrow().scene.label().to_owned()
    }
    pub fn model_changes(&self) -> u32 {
        self.0.borrow().project.model_changes
    }
    pub fn changes(&self) -> u32 {
        self.0.borrow().project.changes
    }
    pub fn background(&self) -> Option<u32> {
        self.0.borrow().project.background
    }
    pub fn set_background(&self, color: Option<u32>) {
        let mut app = self.0.borrow_mut();
        let color = color.or_else(|| default_background(app.scene));
        if color != app.project.background {
            app.project.background = color;
            app.project.changes += 1;
            app.sculpt_trace = None;
            if let Some(renderer) = &mut app.renderer {
                renderer.set_studio_color(color);
            }
        }
    }

    pub fn ready(&self) -> bool {
        let app = self.0.borrow();
        app.is_sculpt()
            && app.defer == 0
            && !app.sculpt_stroke
            && app.sculpt_deformation.is_none()
            && app.sculpt_events.is_empty()
            && app.sculpt_history_actions.is_empty()
            && !app.input.borrow().pending_sculpt_input()
            && app.sculpt_capture_ready()
    }

    pub fn snapshot(&self) -> Result<Vec<u32>, JsValue> {
        if !self.ready() {
            return Err("Waiting for the current edit".into());
        }
        let app = self.0.borrow();
        let revision = app
            .renderer
            .as_ref()
            .and_then(ClipmapRenderer::published_revision)
            .ok_or("No published sculpt")?;
        if let (Some(original), Some(shown)) = (&app.project.preview, &app.project.model) {
            let committed = sculpt_document::rebase(shown, &revision.list, original)?;
            return Ok(sculpt_document::encode_project(
                app.scene.label(),
                &committed,
                Some(original),
            )?);
        }
        Ok(sculpt_document::encode_project(
            app.scene.label(),
            &revision.list,
            app.project.model.as_ref(),
        )?)
    }

    /// Parametric source excludes manual brush edits. A branch can retain
    /// those edits, without replacing the original project in storage.
    pub fn shape_source(&self) -> Option<String> {
        self.0.borrow().project.model.as_ref().map(Model::to_json)
    }

    pub fn sculpt_target(&self, id: &str) -> Result<(), JsValue> {
        let mut app = self.0.borrow_mut();
        if app.sculpt_stroke
            || !app.sculpt_events.is_empty()
            || app.input.borrow().pending_sculpt_input()
        {
            return Err("Finish the current stroke first".into());
        }
        let target = if id.is_empty() {
            None
        } else {
            let model = app.project.model.as_ref().ok_or("No model")?;
            Some((
                id.to_owned(),
                model.sculpt_target(id).ok_or("Unknown sculpt target")?,
            ))
        };
        app.project.local.target = target;
        app.project.local.revision = app.project.model_changes;
        Ok(())
    }

    pub fn take_sculpt_notice(&self) -> Option<String> {
        self.0.borrow_mut().project.local.notice.take()
    }

    pub fn model_mode(&self, enabled: bool) {
        let mut app = self.0.borrow_mut();
        app.stop_model_drag();
        if enabled && !app.project.model_mode {
            let events = app.input.borrow_mut().finish_brush_input();
            app.sculpt_events.extend(events);
        }
        app.project.model_mode = enabled || app.project.preview.is_some();
        let brush =
            !app.project.model_mode && !matches!(app.edit_tool, EditTool::Off | EditTool::CutPipe);
        app.input.borrow_mut().set_brush_enabled(brush);
    }

    pub fn pick_part(&self, x: f64, y: f64) -> Option<String> {
        let app = self.0.borrow();
        let ray = app.pick_ray(x, y)?;
        let list = &app
            .pending_local()
            .map(|(revision, _)| revision.as_ref())
            .or_else(|| {
                app.renderer
                    .as_ref()?
                    .published_revision()
                    .map(|r| r.as_ref())
            })?
            .list;
        let hit =
            sdf_core::inspection::probe_ray(app.project.model.as_ref()?, list, &ray).ok()??;
        let (id, _) = hit.contributions.into_iter().next()?;
        let instance = app
            .project
            .model
            .as_ref()?
            .hit_instance(&id, hit.position.into())?;
        Some(serde_json::json!([id, instance]).to_string())
    }

    /// One center, size and three world-space translation axes per linked copy.
    pub fn part_handles(&self, id: &str) -> Result<String, JsValue> {
        let app = self.0.borrow();
        let model = app.project.model.as_ref().ok_or("No model")?;
        let handles = model.part_handles(id).ok_or("Unknown part")?;
        let values: Vec<_> = handles.into_iter().map(|(bounds,frame)| {
            serde_json::json!({
                "center": bounds.center().to_array(),
                "size": bounds.size().max_element(),
                "axes": [frame.x_axis.truncate().to_array(),frame.y_axis.truncate().to_array(),frame.z_axis.truncate().to_array()],
                "reflected": frame.determinant()<0.,
            })
        }).collect();
        Ok(serde_json::Value::Array(values).to_string())
    }

    /// Camera basis and focal length in CSS pixels, matching pick_ray.
    pub fn model_camera(&self) -> Vec<f64> {
        let app = self.0.borrow();
        let c = app.last_camera;
        let forward = (c.target - c.eye).normalize();
        let right = forward.cross(c.up).normalize();
        let mut result = c.eye.to_array().to_vec();
        result.extend(right.to_array());
        result.extend(right.cross(forward).to_array());
        result.extend(forward.to_array());
        result.push(app.shown_view_height() * 0.5 / (c.fov_y * 0.5).tan());
        result
    }

    pub fn part_spacing(&self) -> f64 {
        self.0
            .borrow()
            .renderer
            .as_ref()
            .and_then(|r| r.level_frame(0))
            .map_or(0., |(_, b)| b / 7.)
    }

    pub fn request_part_surface(&self, id: &str) -> bool {
        let app = &mut *self.0.borrow_mut();
        if let (Some(model), Some(renderer)) = (&app.project.model, &mut app.renderer) {
            renderer.request_part_surface(model, id)
        } else {
            false
        }
    }

    pub fn install_part_bricks(&self, id: &str, source: &str, words: &[u32]) -> bool {
        let Ok(model) = Model::from_json(source) else {
            return false;
        };
        self.0
            .borrow_mut()
            .renderer
            .as_mut()
            .is_some_and(|r| r.prepare_part_bricks(&model, id, words))
    }

    pub fn install_part_warps(&self, id: &str, source: &str, words: &[u32]) -> bool {
        let Ok(model) = Model::from_json(source) else {
            return false;
        };
        let mut app = self.0.borrow_mut();
        let start = app.perf.as_ref().map(Perf::now);
        let installed = app
            .renderer
            .as_mut()
            .is_some_and(|r| r.install_part_warps(&model, id, words));
        if let (Some(perf), Some(t)) = (&app.perf, start) {
            perf.span(
                "part-warp-cache",
                t,
                perf.now(),
                &[
                    ("maps", words.first().copied().unwrap_or(0) as f64),
                    (
                        "error",
                        f32::from_bits(words.get(1).copied().unwrap_or(0)) as f64,
                    ),
                    ("bytes", (words.len() * 4) as f64),
                    ("installed", f64::from(installed)),
                ],
            );
        }
        installed
    }

    /// Zero means a previous edit is still publishing. A negative spacing
    /// leaves unsupported histories on the general composed-field preview.
    pub fn selection_spacing(&self) -> f64 {
        let app = self.0.borrow();
        if !app.project.model_mode
            || app.project.pending_base.is_some()
            || !app.sculpt_capture_ready()
        {
            return 0.;
        }
        let Some(renderer) = &app.renderer else {
            return 0.;
        };
        let Some(r) = renderer.published_revision() else {
            return 0.;
        };
        if app.project.model.is_none() || r.list.has_explicit_materials() {
            return -1.;
        }
        renderer.level_frame(0).map_or(-1., |(_, brick)| brick / 7.)
    }

    pub fn clear_selection_cache(&self) {
        let mut app = self.0.borrow_mut();
        // Keep showing a committed release until the world catches up, even
        // when the user has selected something else in the meantime.
        let publishing = app.project.pending_base.is_some();
        if let Some(renderer) = &mut app.renderer {
            if publishing {
                renderer.stop_waiting_for_selection();
            } else {
                renderer.discard_selection();
            }
        }
    }

    pub fn selection_ready(&self, id: &str) -> bool {
        self.0
            .borrow()
            .renderer
            .as_ref()
            .is_some_and(|r| r.selection_ready(id))
    }

    /// World brush history lives outside shape_source(). Pair the
    /// exact worker input with either the published or the incoming revision.
    pub fn selection_document(&self, id: &str, incoming: bool) -> Result<Vec<u32>, JsValue> {
        let app = self.0.borrow();
        let renderer = app.renderer.as_ref().ok_or("No renderer")?;
        let model = app.project.model.as_ref().ok_or("No model")?;
        let (model, revision) = if incoming {
            let pending = app
                .project
                .pending_base
                .as_ref()
                .ok_or("No pending model")?;
            let (target, _) = renderer
                .selection_handoff_request(id)
                .ok_or("Selection changed")?;
            (pending.in_flight.as_ref().map_or(model, |p| &p.0), target)
        } else {
            (
                model,
                renderer.published_revision().ok_or("No published model")?,
            )
        };
        Ok(sculpt_document::encode_project(
            "sculpt",
            &revision.list,
            Some(model),
        )?)
    }

    pub fn selection_handoff(&self, id: &str) -> Option<String> {
        let app = self.0.borrow();
        let renderer = app.renderer.as_ref()?;
        let (target, local) = renderer.selection_handoff_request(id)?;
        let pending = app.project.pending_base.as_ref()?;
        let selected = pending.selection.as_ref()?;
        let spacing = renderer.level_frame(0)?.1 / 7.;
        let reuse = if selected.queued_scale == 1. {
            local
        } else {
            0
        };
        Some(
            serde_json::json!({"number":target.number,"spacing":spacing,"reuse":reuse}).to_string(),
        )
    }

    pub fn stage_selection(&self, id: &str, number: f64, data: &[u32], started: f64) {
        let mut app = self.0.borrow_mut();
        let accepted = app
            .renderer
            .as_mut()
            .is_some_and(|r| r.stage_selection(id, number as u64, data));
        if let Some(perf) = &app.perf {
            perf.span(
                "selection-handoff",
                started,
                perf.now(),
                &[
                    ("revision", number),
                    ("accepted", f64::from(accepted)),
                    ("reused", f64::from(data.get(3).copied().unwrap_or(0))),
                ],
            );
        }
    }

    pub fn prepare_selection(&self, id: String, changes: u32, data: &[u32], started: f64) -> bool {
        if self.selection_spacing() <= 0. || self.model_changes() != changes {
            return false;
        }
        let mut app = self.0.borrow_mut();
        let accepted = app
            .renderer
            .as_mut()
            .is_some_and(|r| r.prepare_selection(id, data));
        if let Some(perf) = &app.perf {
            perf.span(
                "selection-plan",
                started,
                perf.now(),
                &[
                    ("bytes", (data.len() * 4) as f64),
                    ("accepted", f64::from(accepted)),
                    (
                        "spacing",
                        data.get(7).map_or(0., |v| f32::from_bits(*v) as f64),
                    ),
                    ("interiorPages", data.get(29).copied().unwrap_or(0) as f64),
                ],
            );
        }
        accepted
    }

    pub fn preview_selection(
        &self,
        id: &str,
        tool: &str,
        axis: usize,
        value: f64,
        timestamp: f64,
    ) -> bool {
        let mut app = self.0.borrow_mut();
        if !app.project.model_mode {
            return false;
        }
        let base_scale = if let Some(pending) = &app.project.pending_base {
            let Some(active) = pending.selection.as_ref().filter(|s| s.id == id) else {
                return false;
            };
            active.latest_scale
        } else if app.sculpt_capture_ready() {
            1.
        } else {
            return false;
        };
        let scale = base_scale * if tool == "Scale" { value } else { 1. };
        let Some(pose) = app.project.model.as_ref().and_then(|model| {
            model.part_poses(
                id,
                axis,
                (tool == "Move").then_some(value),
                (tool == "Rotate").then_some(value),
                scale,
            )
        }) else {
            return false;
        };
        let ready = app
            .renderer
            .as_ref()
            .is_some_and(|r| r.selection_covers(id, &pose));
        // Retiring a previous Grab during fine refill would also clear
        // the new pose. Hand ownership to Model on the first sample.
        if app.project.drag.is_none() {
            app.clear_sculpt_volume();
        }
        let drag = app.project.drag.get_or_insert_with(ModelDrag::default);
        let sample = Some((ModelSample::Pose(id.to_owned(), pose), timestamp));
        if ready {
            drag.pending = sample;
            drag.when_ready = None;
        } else {
            drag.when_ready = sample;
        }
        ready
    }

    pub fn preview_transform(&self, source: String, timestamp: f64) {
        let mut app = self.0.borrow_mut();
        if app.project.model_mode
            && (app.sculpt_capture_ready() || app.project.pending_base.is_some())
        {
            if app.project.drag.is_none() {
                app.clear_sculpt_volume();
            }
            app.project
                .drag
                .get_or_insert_with(ModelDrag::default)
                .pending = Some((ModelSample::Source(source), timestamp));
        }
    }

    pub fn cancel_transform(&self) {
        let mut app = self.0.borrow_mut();
        app.stop_model_drag();
        // A second gesture may have temporarily replaced the release preview.
        if let Some(pending) = &app.project.pending_base {
            let restore = pending
                .selection
                .as_ref()
                .and_then(|s| Some((s.id.clone(), s.pose(app.project.model.as_ref()?, 1.)?)));
            if let Some((id, pose)) = restore {
                if app
                    .renderer
                    .as_mut()
                    .is_some_and(|r| r.set_selection_pose(&id, pose))
                {
                    return;
                }
            }
            if let Some(source) = app.project.model.as_ref().map(Model::to_json) {
                let _ = app.try_model_drag(&source, true);
            }
        }
    }

    pub fn edit_shape(
        &self,
        source: &str,
        preview: bool,
        part: Option<String>,
        scale: Option<f64>,
    ) -> Result<(), JsValue> {
        // A subsequent manual gesture can overtake background refinement.
        if !self.ready() && (preview || self.0.borrow().project.pending_base.is_none()) {
            return Err("Waiting for the current edit".into());
        }
        let mut app = self.0.borrow_mut();
        if !app.project.model_mode || (!preview && app.project.preview.is_some()) {
            return Err("Finish the current preview first".into());
        }
        let before = app.install_shape(
            Model::from_json(source)?,
            !preview,
            part.as_deref().zip(scale),
            None,
        )?;
        if preview {
            app.project.preview.get_or_insert(before);
        } else {
            app.commit_shape(before);
        }
        Ok(())
    }

    pub fn finish_preview(&self, apply: bool) -> Result<(), JsValue> {
        let mut app = self.0.borrow_mut();
        let before = app.project.preview.clone().ok_or("No proposal")?;
        if apply {
            app.commit_shape(before);
        } else {
            app.replace_shape(before)?;
        }
        app.project.preview = None;
        Ok(())
    }

    pub fn shape_document(&self, source: &str, retain: bool) -> Result<Vec<u32>, JsValue> {
        let next = Model::from_json(source)?;
        let list = if retain {
            if !self.ready() {
                return Err("Waiting for the current edit".into());
            }
            let app = self.0.borrow();
            let old = app.project.model.as_ref().ok_or("No parametric model")?;
            let revision = app
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::published_revision)
                .ok_or("No published sculpt")?;
            sculpt_document::rebase(old, &revision.list, &next)?
        } else {
            next.compile()?
        };
        Ok(sculpt_document::encode_project(
            "sculpt",
            &list,
            Some(&next),
        )?)
    }

    pub fn view(&self) -> Vec<f64> {
        let app = self.0.borrow();
        let c = app.camera;
        let mut view = c.target.to_array().to_vec();
        view.extend([c.yaw, c.pitch, c.distance, c.fov_y]);
        view.extend(c.orientation.to_array());
        view.extend(app.symmetry.snapshot());
        view
    }

    // WebGPU swapchain images expire at the end of the task. Draw to a
    // small canvas immediately after present, then encode asynchronously.
    pub fn thumbnail(&self, callback: js_sys::Function) {
        self.0.borrow_mut().project.thumbnail = Some(callback);
    }

    pub fn open(
        &self,
        name: &str,
        data: &[u32],
        view: &[f64],
        color: Option<u32>,
    ) -> Result<(), JsValue> {
        let scene = SceneId::from_name(name)
            .filter(|s| s.is_sculpt())
            .ok_or("Unknown sculpture")?;
        let (list, model, view) = if data.is_empty() {
            (None, None, None)
        } else {
            let doc = sculpt_document::decode(data)?;
            if doc.scene != scene.label() {
                return Err("Project scene mismatch".into());
            }
            let camera = if doc.model.is_some() && view.is_empty() {
                let b = doc.list.aabb();
                let canvas = self.0.borrow().canvas;
                let aspect = f64::from(canvas.client_width().max(1))
                    / f64::from(canvas.client_height().max(1));
                let mut c = OrbitCamera {
                    yaw: 0.,
                    pitch: 0.,
                    target: b.center(),
                    ..Default::default()
                };
                let height = (b.size().y * 1.36).max(b.size().x * 1.12 / aspect);
                c.distance = (0.5 * (b.size().z + height / (0.5 * c.fov_y).tan())).max(0.1);
                (c, symmetry::Settings::default())
            } else {
                read_view(view)?
            };
            (Some(doc.list), doc.model, Some(camera))
        };
        self.0.borrow_mut().pending_scene = Some(scene);
        let opening = Opening {
            list,
            model,
            view,
            background: color.or_else(|| default_background(scene)),
        };
        self.build(Some(opening))
    }
}

/// Pure geometry operations are callable in a dedicated worker without a GPU.
#[wasm_bindgen]
pub fn shape_preview(
    source: &str,
    view: &str,
    mode: &str,
    size: usize,
    span: f64,
    isolate: &str,
) -> Result<Vec<u8>, JsValue> {
    let mut model = Model::from_json(source)?;
    if !isolate.is_empty() {
        model = model.isolate(isolate)?;
    }
    let list = model.compile()?;
    Ok(sdf_core::inspection::render(&list, view, mode, size, span)?)
}

#[wasm_bindgen]
pub fn shape_probe(source: &str, view: &str, x: f64, y: f64, span: f64) -> Result<String, JsValue> {
    let model = Model::from_json(source)?;
    let hit = sdf_core::inspection::probe(&model, view, x, y, span)?;
    Ok(serde_json::json!(hit).to_string())
}

#[wasm_bindgen]
pub fn shape_layout(source: &str) -> Result<String, JsValue> {
    Ok(Model::from_json(source)?.layout_json())
}

#[wasm_bindgen]
pub fn shape_parameters(source: &str) -> Result<String, JsValue> {
    let model = Model::from_json(source)?;
    serde_json::to_string(&model.parameters()).map_err(|e| e.to_string().into())
}

#[wasm_bindgen]
pub fn shape_patch(source: &str, changes: &str) -> Result<String, JsValue> {
    let model = Model::from_json(source)?;
    let values: Vec<(String, f64)> = serde_json::from_str(changes).map_err(|e| e.to_string())?;
    Ok(model.patch(&values)?.to_json())
}

#[wasm_bindgen]
pub fn shape_sample(source: &str, points: &[f64]) -> Result<Vec<f64>, JsValue> {
    if points.len() % 3 != 0 || !points.iter().all(|v| v.is_finite()) {
        return Err("Expected finite xyz triples".into());
    }
    let list = Model::from_json(source)?.compile()?;
    Ok(points
        .chunks_exact(3)
        .map(|p| list.eval(Vec3::from_slice(p)))
        .collect())
}

#[wasm_bindgen]
pub fn shape_fit(
    source: &str,
    masks: &str,
    variables: &str,
    span: f64,
    rounds: usize,
) -> Result<String, JsValue> {
    use sdf_core::inspection::{MaskTarget, Variable, fit};
    let model = Model::from_json(source)?;
    let masks: Vec<(String, usize, Vec<u8>)> =
        serde_json::from_str(masks).map_err(|e| e.to_string())?;
    let targets: Vec<_> = masks
        .into_iter()
        .map(|(view, size, hit)| MaskTarget { view, size, hit })
        .collect();
    let vars: Vec<Variable> = serde_json::from_str(variables).map_err(|e| e.to_string())?;
    let result = fit(&model, &targets, &vars, span, rounds)?;
    Ok(
        serde_json::json!({"model": result.model, "before": result.before, "after": result.after})
            .to_string(),
    )
}

#[wasm_bindgen]
pub fn shape_project_selection(
    document: &[u32],
    id: &str,
    spacing: f64,
    reuse: u32,
) -> Result<Vec<u32>, JsValue> {
    let project = sculpt_document::decode(document)?;
    Ok(sdf_gpu::plan_project_selection(
        &project, id, spacing, reuse,
    )?)
}

#[wasm_bindgen]
pub fn shape_selection(
    source: &str,
    id: &str,
    spacing: f64,
    reuse: u32,
) -> Result<Vec<u32>, JsValue> {
    let model = Model::from_json(source)?;
    Ok(sdf_gpu::plan_selection(&model, id, spacing, reuse)?)
}

#[wasm_bindgen]
pub fn shape_part_warps(source: &str, id: &str, spacing: f64) -> Result<Vec<u32>, JsValue> {
    Ok(sdf_gpu::plan_part_warps(
        &Model::from_json(source)?,
        id,
        spacing,
    ))
}

#[wasm_bindgen]
pub fn shape_part_bricks(source: &str, id: &str, spacing: f64) -> Result<Vec<u32>, JsValue> {
    Ok(sdf_gpu::plan_part_bricks(
        &Model::from_json(source)?,
        id,
        spacing,
    )?)
}
