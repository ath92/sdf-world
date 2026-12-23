//! The browser owns storage and names. The viewer owns the published model,
//! studio backdrop, camera and symmetry settings.
use super::*;
use sdf_core::{Quat, sculpt_document};

#[wasm_bindgen]
pub struct Workspace(pub(super) Rc<RefCell<App>>);

#[derive(Default)]
pub(super) struct ProjectState {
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
        Ok(sculpt_document::encode(app.scene.label(), &revision.list)?)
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
        let (list, view) = if data.is_empty() {
            (None, None)
        } else {
            let doc = sculpt_document::decode(data)?;
            if doc.scene != scene.label() {
                return Err("Project scene mismatch".into());
            }
            (Some(doc.list), Some(read_view(view)?))
        };
        self.0.borrow_mut().pending_scene = Some(scene);
        let opening = Opening {
            list,
            view,
            background: color.or_else(|| default_background(scene)),
        };
        self.build(Some(opening))
    }
}
