//! The browser owns storage and names. The viewer owns the published model,
//! studio backdrop, camera and symmetry settings.
use super::*;
use sdf_core::{Quat, model::Model, sculpt_document};

#[wasm_bindgen]
pub struct Workspace(pub(super) Rc<RefCell<App>>);

#[derive(Default)]
pub(super) struct ProjectState {
    pub model: Option<Model>,
    pub changes: u32,
    pub model_changes: u32,
    pub background: Option<u32>,
    pub thumbnail: Option<js_sys::Function>,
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

impl Workspace {
    fn build(&self, opening: Option<Opening>) -> Result<(), JsValue> {
        let mut app = self.0.borrow_mut();
        let first = !app.built;
        if first {
            let walking = app.input.borrow().walking();
            app.player = walking.then(PlayerPhysics::default);
        }
        app.rebuild_project(false, opening)?;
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
