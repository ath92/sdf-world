//! Brushes edit an operand before it enters the model's CSG tree. The preview
//! evaluates the recomposed scene to keep neighboring cuts and blends intact.
use super::*;
use sdf_core::{
    Mat4,
    model::{LocalEdit, SculptTarget},
    sculpt_document,
};

#[derive(Default)]
pub(super) struct LocalState {
    pub target: Option<(String, SculptTarget)>,
    pub revision: u32,
    pub stroke: Option<Stroke>,
    pub notice: Option<String>,
}

pub(super) struct Stroke {
    view: SculptView,
    base: RevisionRef,
    previous_patch: Option<Aabb>,
    pub moving_until: Option<Instant>,
    path: dab::StrokePath,
    tool: EditTool,
    radius: f64,
    spacing: f64,
    strength: f64,
    blend: f64,
    pub symmetry: Symmetry,
    edits: Vec<LocalEdit>,
    dirty: bool,
    pub deform: Option<ActiveDeformation>,
    pub inverse: Mat4,
}

impl Stroke {
    fn dab(&mut self, target: &SculptTarget, world: Vec3, invert: bool) {
        let Some((inv, p)) = target.pick(&self.base.list, world) else {
            return;
        };
        let tool = if invert {
            self.tool.swapped()
        } else {
            self.tool
        };
        let Some(op) = tool.op(self.radius, self.blend) else {
            return;
        };
        let normal = dab::surface_normal(&target.solid, p);
        let center =
            dab::strength_dab_centre(p, normal, self.radius, self.strength, op.is_subtract());
        self.inverse = inv;
        self.edits
            .push(LocalEdit::dab(center, self.radius, op, self.symmetry));
        self.dirty = true;
    }

    fn bounds(&self, target: &SculptTarget) -> Aabb {
        let mut area = Aabb::empty();
        for edit in &self.edits {
            area = area.union(&target.bounds(edit));
        }
        let displacement = match &self.base.list.edits()[0].node {
            Node::Deform { field, .. } => field.max_displacement(),
            _ => 0.,
        };
        area.expand(self.radius * 0.25 + target.blend + displacement)
    }
}

impl App {
    pub(super) fn refresh_local_target(&mut self) {
        let local = &mut self.project.local;
        if local.revision != self.project.model_changes && local.stroke.is_none() {
            local.revision = self.project.model_changes;
            if let Some((id, _)) = local.target.take() {
                local.target = self
                    .project
                    .model
                    .as_ref()
                    .and_then(|m| m.sculpt_target(&id))
                    .map(|t| (id, t));
            }
        }
    }

    pub(super) fn pending_local(&self) -> Option<&(RevisionRef, Aabb)> {
        self.project.pending_base.as_ref()?.accepted.as_ref()
    }

    fn start_local(&mut self, press: input::BrushPress) -> Option<Stroke> {
        let view = self.sculpt_view();
        let (x, y) = press.position;
        let ray = self.pick_ray_for(&view, x, y)?;
        let base = self
            .pending_local()
            .map(|(r, _)| r.clone())
            .or_else(|| self.renderer.as_ref()?.published_revision_ref())?;
        let (_, point) = self.sculpt_picker.trace(&base, ray)?;
        let (id, target) = self.project.local.target.as_ref()?;
        let radius = self.brush_radius();
        let Some((inverse, p)) = target.pick(&base.list, point) else {
            self.project.local.notice = Some(format!(
                "Brush the visible surface of {} or switch to World.",
                id.replace('_', " ")
            ));
            return None;
        };
        let tool = if press.invert {
            self.edit_tool.swapped()
        } else {
            self.edit_tool
        };
        if tool.adds_material() == Some(true) && self.selected_material().is_some() {
            self.project.local.notice =
                Some("Choose Inherit surface for part sculpting, or paint in World.".into());
            return None;
        }
        let symmetry = self.symmetry.active();
        let radius_px = self.brush_radius_px(point).max(0.5);
        let deform = if tool.is_deformation() {
            let forward = (view.camera.target - view.camera.eye).normalize_or_zero();
            let right = forward.cross(view.camera.up).normalize_or_zero();
            let up = right.cross(forward);
            let before = self.session.as_ref()?.deformation();
            Some(ActiveDeformation {
                tool,
                symmetry,
                centre: p,
                normal: dab::surface_normal(&target.solid, p),
                radius,
                radius_px,
                strength: self.deformation_strength,
                right: inverse.transform_vector3(right),
                up: inverse.transform_vector3(up),
                press: (x, y),
                target: (x, y),
                target_timestamp: Some(press.timestamp),
                released: false,
                volume_preview: false,
                last_warp: None,
                last_preview: None,
                pacing: Default::default(),
                stroke: DeformationStroke {
                    after: before.clone(),
                    before,
                },
            })
        } else {
            None
        };
        let mut stroke = Stroke {
            view,
            base,
            previous_patch: self.renderer.as_ref()?.model_patch_bounds(),
            moving_until: None,
            path: dab::StrokePath::new(press.position),
            tool: self.edit_tool,
            radius,
            spacing: (radius_px * SCULPT_DAB_SPACING_FRACTION).max(2.),
            strength: self.brush_strength,
            blend: self.smoothness,
            symmetry,
            edits: Vec::new(),
            dirty: false,
            deform,
            inverse,
        };
        if stroke.deform.is_none() {
            stroke.dab(target, point, press.invert);
        }
        self.clear_sculpt_volume();
        Some(stroke)
    }

    fn update_local(&mut self, stroke: &mut Stroke, position: (f64, f64), invert: bool) {
        if let Some(active) = &mut stroke.deform {
            active.target = position;
            stroke.edits.clear();
            stroke.edits.extend(active.warp().map(LocalEdit::warp));
            stroke.dirty = true;
            return;
        }
        let Some((_, target)) = &self.project.local.target else {
            return;
        };
        for (x, y) in stroke.path.advance(position, stroke.spacing) {
            let Some(ray) = self.pick_ray_for(&stroke.view, x, y) else {
                continue;
            };
            if let Some((_, point)) = self.sculpt_picker.trace(&stroke.base, ray) {
                stroke.dab(target, point, invert);
            }
        }
    }

    fn show_local(&mut self, stroke: &mut Stroke, release: bool) -> Result<(), String> {
        let (id, target) = self
            .project
            .local
            .target
            .as_ref()
            .ok_or("Missing sculpt target")?;
        let start = self.perf.as_ref().map(Perf::now);
        let id = id.clone();
        let bounds = stroke.bounds(target);
        let current = self.project.model.as_ref().ok_or("Missing model")?;
        let next = current.sculpted(&id, &stroke.edits)?;
        let mut side = 0;
        if release {
            self.install_shape(next, true, None, Some(bounds))?;
            self.sculpt_strokes
                .extend(stroke.edits.iter().map(|_| SculptStroke::Local(id.clone())));
            self.sculpt_redo.clear();
            self.project.model_edited();
        } else {
            let bounds = self
                .pending_local()
                .map_or(bounds, |(_, area)| area.union(&bounds));
            let bounds = stroke.previous_patch.map_or(bounds, |p| p.union(&bounds));
            let list = sculpt_document::rebase(current, &stroke.base.list, &next)?;
            side = self
                .renderer
                .as_mut()
                .ok_or("No renderer")?
                .preview_part_region(
                    &list,
                    bounds,
                    self.camera.to_camera(),
                    ModelPreviewQuality::Interactive(self.project.resolution.budget()),
                )?;
            if side == 0 {
                stroke.moving_until = Some(Instant::now() + TURN_QUALITY_HOLD);
            }
        }
        self.sculpt_trace = None;
        if let (Some(perf), Some(start)) = (&self.perf, start) {
            perf.span(
                "local-sculpt",
                start,
                perf.now(),
                &[
                    ("released", f64::from(release)),
                    ("gridSide", f64::from(side)),
                    (
                        "surfaceEdits",
                        f64::from(self.renderer.as_ref().map_or(0, |r| r.part_surface_edits())),
                    ),
                    (
                        "cachedBricks",
                        f64::from(
                            self.renderer
                                .as_ref()
                                .is_some_and(|r| r.part_bricks_active()),
                        ),
                    ),
                    ("edits", stroke.edits.len() as f64),
                ],
            );
        }
        Ok(())
    }

    pub(super) fn restore_local(
        &mut self,
        model: sdf_core::model::Model,
        id: &str,
        edit: &LocalEdit,
    ) -> Result<(), String> {
        let target = model.sculpt_target(id).ok_or("Missing sculpt target")?;
        let mut bounds = target.bounds(edit).expand(target.blend);
        if let Some(session) = &self.session {
            if let Node::Deform { field, .. } = &session.base_list().edits()[0].node {
                bounds = bounds.expand(field.max_displacement());
            }
        }
        self.install_shape(model, true, None, Some(bounds))
            .map(|_| ())
    }

    pub(super) fn paint_local(&mut self, frame: &input::FrameInput) -> bool {
        let mut stroke = self.project.local.stroke.take();
        let mut owns = stroke.is_some();
        let mut release = !self.sculpt_history_actions.is_empty();
        while !release {
            let Some(event) = self.sculpt_events.front().copied() else {
                break;
            };
            if matches!(event, SculptEvent::Press(_))
                && self.pending_local().is_none()
                && (!self.can_queue_sculpt_edit() || !self.sculpt_capture_ready())
            {
                owns = true;
                break;
            }
            self.sculpt_events.pop_front();
            match event {
                SculptEvent::Press(press) => {
                    stroke = self.start_local(press);
                    owns |= stroke.is_some();
                }
                SculptEvent::Move(p, _) | SculptEvent::Release(p, _) => {
                    if let Some(s) = &mut stroke {
                        self.update_local(s, p, frame.invert);
                        release = matches!(event, SculptEvent::Release(..));
                    }
                }
            }
        }
        if let Some(mut s) = stroke {
            let mut clear = false;
            if s.edits.is_empty() {
                clear = s.dirty;
            } else if release || (s.dirty && self.gpu.can_present()) {
                if let Err(error) = self.show_local(&mut s, release) {
                    self.project.local.notice = Some(error);
                    clear = true;
                }
                s.dirty = false;
            }
            if clear {
                // A zero-length Grab or rejected release must not hide a
                // previous accepted stroke that is still publishing.
                let pending = self
                    .pending_local()
                    .cloned()
                    .or_else(|| Some((s.base.clone(), s.previous_patch?)));
                if let Some(r) = &mut self.renderer {
                    r.clear_sculpt_volume();
                    if let Some((revision, region)) = pending {
                        if r.preview_part_region(
                            &revision.list,
                            region,
                            self.camera.to_camera(),
                            ModelPreviewQuality::Interactive(self.project.resolution.budget()),
                        )
                        .is_ok()
                        {
                            r.retain_sculpt_volume_for_commit(revision);
                        }
                    }
                }
                self.sculpt_trace = None;
                s.dirty = false;
            }
            if !release {
                self.project.local.stroke = Some(s);
            }
        }
        self.sculpt_stroke = self.project.local.stroke.is_some();
        owns
    }
}
