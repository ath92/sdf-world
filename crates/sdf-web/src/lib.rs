//! Browser sculpting workspace and viewer for the field-only SDF clipmap.
//!
//! The native `sdf-app` shell owns winit and egui. This crate is the same
//! renderer without a window system: WebGPU through `wgpu`, a DOM HUD, and a
//! timer-driven frame loop. It deliberately supports one backend, the
//! product clipmap path; the teacher/brickmap debug backends stay native.
//!
//! Query parameters (also handy for captures):
//!   `scene=sculpt|sculpt_portrait|sculpt_rover|sculpt_snow_cone|cake_world|large_world|fbm_world|mesh_csg|cake_world_mesh|csg|golden:menger|example:...` (default: `sculpt`)
//!   `quality=540|720|900|1080`
//!   `pose=hero_eye|hero_air|mid_air|far_eye|edge_out|cave`
//!   `debug=shaded|depth|normal|steps|hit|sdf|level|updates|shadow|bricks`
//!   `shadows=0|1`

#![cfg(target_arch = "wasm32")]

mod actors;
mod camera;
mod dab;
mod edit_worker;
mod gpu;
mod input;
mod local_sculpt;
mod lod;
mod mesh_csg;
mod perf;
mod preview_pacing;
mod projects;
mod scenes;
mod shooter;
mod symmetry;

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::{Arc, Weak};
use std::time::Duration;

use actors::ActorDemo;
use camera::OrbitCamera;
use edit_worker::BrowserEditWorker;
use gpu::{Gpu, StreamFence};
use input::{Input, SculptEvent};
use lod::ExtraLod;
use perf::Perf;
use preview_pacing::{EDIT_PLAN_MS, FRAME_DELAY_MS, PreviewPacing};
use scenes::SceneId;
use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, atlas_capacity};
use sdf_core::deform::{DEFORM_SPACING, MAX_GRAB_FRACTION, MAX_PINCH_STRENGTH};
use sdf_core::examples::{
    CAKE_WORLD_CLIPMAP_EXTENT, CAKE_WORLD_FLY_SPEED, CAKE_WORLD_NAME,
    CAKE_WORLD_STREAM_BASE_EXTENT, CAKE_WORLD_STREAM_LEVELS, SCULPT_EXAMPLE_SCALE,
    SCULPT_STREAM_BASE_EXTENT, SCULPT_STREAM_LEVELS, example_materials, example_pose,
    example_walk_pose, three_uprights,
};
use sdf_core::player::{CutPipe, PlayerPhysics};
use sdf_core::revision::{DeformationState, EditSession};
use sdf_core::{
    Aabb, Camera, Coverage, EditHandle, EditList, EditOp, Material, MaterialId, Node, Ray,
    RenderSettings, RevisionRef, SceneRevision, Symmetry, Vec3, Warp,
};
use sdf_gpu::{
    ClipmapMaterialSampling, ClipmapNormalSource, ClipmapRenderConfig, ClipmapRenderer, DebugView,
    ModelPreviewQuality, atlas_side_for_limits,
};
use shooter::Shooter;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    Document, HtmlButtonElement, HtmlCanvasElement, HtmlElement, HtmlInputElement,
    HtmlSelectElement,
};
use web_time::Instant;

struct Quality {
    short: &'static str,
    label: &'static str,
    width: u32,
    height: u32,
}

const QUALITIES: &[Quality] = &[
    Quality {
        short: "540",
        label: "540p",
        width: 960,
        height: 540,
    },
    Quality {
        short: "720",
        label: "720p",
        width: 1280,
        height: 720,
    },
    Quality {
        short: "900",
        label: "900p",
        width: 1600,
        height: 900,
    },
    Quality {
        short: "1080",
        label: "1080p",
        width: 1920,
        height: 1080,
    },
];

#[derive(Clone, Copy)]
struct ViewOutput {
    size: (u32, u32),
    aspect: f64,
    fill_viewport: bool,
}

impl ViewOutput {
    fn for_canvas(quality: &Quality, canvas: &HtmlCanvasElement, sculpt: bool) -> Self {
        let width = canvas.client_width();
        let height = canvas.client_height();
        if width > 0 && height > 0 && (sculpt || width < height) {
            let aspect = f64::from(width) / f64::from(height);
            // Sculpt fills the canvas at every aspect ratio. Fit the trace inside
            // the preset textures, keeping its pixel count within the quality budget.
            let trace_height = f64::from(quality.height).min(f64::from(quality.width) / aspect);
            Self {
                size: (
                    ((trace_height * aspect).round() as u32).clamp(1, quality.width),
                    (trace_height.round() as u32).clamp(1, quality.height),
                ),
                aspect,
                fill_viewport: true,
            }
        } else {
            Self {
                size: (quality.width, quality.height),
                aspect: f64::from(quality.width) / f64::from(quality.height),
                fill_viewport: false,
            }
        }
    }
}

/// Brush radii for the 1-9 preset keys, matching the slider's 0.05 m grid.
const BRUSH_PRESETS: [f64; 9] = [0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00, 4.00];
/// Brush presets for the bounded sculptures, from small details to broad strokes.
const SCULPT_BRUSH_PRESETS: [f64; 9] = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80];
/// Sculpt sphere dabs are emitted this many projected brush radii apart while
/// dragging. Each dab is an independent sphere edit, as in the world brush.
const SCULPT_DAB_SPACING_FRACTION: f64 = 0.25;
/// Deformation previews replace the previous preview, so their fine-level bake
/// is repeated for every pointer sample. Lowering this threshold defers the
/// finest level even for small brushes, publishing coarse approximations first
/// while L0 refills are held. Override with `perf_progressive_deformation_cells=N`.
const SCULPT_DEFORMATION_PROGRESSIVE_EDIT_MIN_CELLS: usize = 512;
/// Coarse preview spacing while L0 refills are held for a deformation gesture.
/// Larger brushes need fewer stale preview targets; override with
/// `perf_deform_preview_interval_ms=N`.
const DEFAULT_HELD_DEFORM_PREVIEW_INTERVAL_MS: f64 = 400.0;
/// The wider opening views of the examples need a larger near level to
/// include details near both the top and the base.
const SCULPT_EXAMPLE_STREAM_BASE_EXTENT: f64 = 3.2 * SCULPT_EXAMPLE_SCALE;
/// Material-picker value for the editable custom material, after the presets.
const MATERIAL_CUSTOM: usize = sdf_core::EDITOR_MATERIAL_PRESETS.len() + 1;
/// Starting point for a custom material before the user edits a preset.
const DEFAULT_CUSTOM_MATERIAL: Material = Material::new([228, 221, 208], 0.0, 0.5);

const DEFAULT_QUALITY: usize = 1;
const WORLD_ATLAS_SIDE: u32 = 512;
// Brushes can cover more of the fine clipmap on the blank clay sphere than
// on the physically larger examples, so reserve more slots for stroke undo.
const SCULPT_CLAY_ATLAS_SIDE: u32 = 320;
const SCULPT_EXAMPLE_ATLAS_SIDE: u32 = 256;
const DEFAULT_STREAM_BUDGET: usize = 512;
const TURN_TRACE_HEIGHT: u32 = 540;
const FAST_TURN_DEGREES_PER_SECOND: f64 = 35.0;
const TURN_QUALITY_HOLD: Duration = Duration::from_millis(120);
/// Camera distances traveled per viewport height of finger separation.
const PINCH_TRAVEL_SCALE: f64 = 4.0;
const CAMERA_PLAN_MS: f64 = 4.0;
const BACKGROUND_PLAN_CAP: Duration = Duration::from_millis(4);
const FRAME_RESERVE: Duration = Duration::from_millis(2);
const SPRAY_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 30);
const STROKE_BATCH_SIZE: usize = 2;

#[wasm_bindgen]
pub async fn prepare(edit_worker_url: Option<String>) -> Result<projects::Workspace, JsValue> {
    console_error_panic_hook::set_once();
    init_logging();

    let window = web_sys::window().ok_or_else(|| JsValue::from_str("no window"))?;
    let document = window
        .document()
        .ok_or_else(|| JsValue::from_str("no document"))?;
    let canvas: HtmlCanvasElement = document
        .get_element_by_id("view")
        .ok_or_else(|| JsValue::from_str("missing #view canvas"))?
        .dyn_into()
        .map_err(|_| JsValue::from_str("#view is not a canvas"))?;
    // The surface borrows the canvas for the life of the page.
    let canvas: &'static HtmlCanvasElement = Box::leak(Box::new(canvas));

    let starts = js_sys::Reflect::get(&window, &JsValue::from_str("__sdfStarts"))
        .ok()
        .and_then(|value| value.as_f64())
        .unwrap_or(0.0);
    set_global("__sdfStarts", &JsValue::from_f64(starts + 1.0));
    let hud = Hud::new(&document)?;
    hud.set_overlay(true, "Starting WebGPU…");
    // Two frames so the overlay is painted before the adapter request and the
    // first (synchronous) scene build can block the main thread.
    next_frame().await;
    next_frame().await;

    let measure_gpu = Perf::gpu_requested();
    let limit_frame_queue = input::query_param("perf_frame_queue").as_deref() != Some("0");
    let normals = input::query_param("normals")
        .and_then(|name| ClipmapNormalSource::from_name(&name))
        .unwrap_or(ClipmapNormalSource::Atlas);
    let gpu = Gpu::new(
        canvas,
        measure_gpu,
        limit_frame_queue,
        normals.atlas_bytes(WORLD_ATLAS_SIDE),
    )
    .await
    .map_err(|error| JsValue::from_str(&error))?;
    let edit_worker_url = (input::query_param("perf_edit_worker").as_deref() != Some("0"))
        .then(|| edit_worker_url.unwrap_or_else(|| "edit_worker.js".into()));
    if let Some(adapter_line) = hud.adapter() {
        let name = gpu.adapter_name.trim();
        let planning = if edit_worker_url.is_some() {
            "edit worker for streaming worlds"
        } else {
            "single-threaded planning"
        };
        adapter_line.set_inner_text(&if name.is_empty() {
            format!("WebGPU · wasm · {planning}")
        } else {
            format!("WebGPU · {name} · {planning}")
        });
    }

    let app = App::new(gpu, canvas, document, hud, edit_worker_url, normals)?;
    let app = Rc::new_cyclic(|this| {
        RefCell::new(App {
            self_ref: this.clone(),
            ..app
        })
    });
    // Viewport controls determine the spawn pose for the first clipmap.
    let resize = input::watch_viewport(canvas, app.borrow().input.clone());
    Box::leak(Box::new(resize));
    // The chooser can stay open indefinitely. Keep the device ready, but
    // allocate the clipmap, workers and frame loop only for the chosen scene.
    Ok(projects::Workspace(app))
}

fn init_logging() {
    console_error_panic_hook::set_once();
    struct Console;
    impl log::Log for Console {
        fn enabled(&self, metadata: &log::Metadata) -> bool {
            metadata.level() <= log::Level::Info
        }
        fn log(&self, record: &log::Record) {
            if !self.enabled(record.metadata()) {
                return;
            }
            let line = format!("{}: {}", record.level(), record.args());
            match record.level() {
                log::Level::Error => web_sys::console::error_1(&line.into()),
                log::Level::Warn => web_sys::console::warn_1(&line.into()),
                _ => web_sys::console::log_1(&line.into()),
            }
        }
        fn flush(&self) {}
    }
    static LOGGER: Console = Console;
    let _ = log::set_logger(&LOGGER).map(|()| log::set_max_level(log::LevelFilter::Info));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditTool {
    Off,
    Add,
    Cut,
    SmoothAdd,
    SmoothCut,
    CutPipe,
    Grab,
    Pinch,
    Expand,
}

impl EditTool {
    const ALL: [Self; 9] = [
        Self::Off,
        Self::Add,
        Self::Cut,
        Self::SmoothAdd,
        Self::SmoothCut,
        Self::CutPipe,
        Self::Grab,
        Self::Pinch,
        Self::Expand,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Add => "add sphere",
            Self::Cut => "cut sphere",
            Self::SmoothAdd => "smooth union",
            Self::SmoothCut => "smooth subtract",
            Self::CutPipe => "cut pipe",
            Self::Grab => "grab",
            Self::Pinch => "pinch",
            Self::Expand => "expand",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Add => 1,
            Self::Cut => 2,
            Self::SmoothAdd => 3,
            Self::SmoothCut => 4,
            Self::CutPipe => 5,
            Self::Grab => 6,
            Self::Pinch => 7,
            Self::Expand => 8,
        }
    }

    fn from_index(index: usize) -> Option<Self> {
        Self::ALL.get(index).copied()
    }

    fn is_deformation(self) -> bool {
        matches!(self, Self::Grab | Self::Pinch | Self::Expand)
    }

    fn is_smooth(self) -> bool {
        matches!(self, Self::SmoothAdd | Self::SmoothCut)
    }

    fn adds_material(self) -> Option<bool> {
        match self {
            Self::Add | Self::SmoothAdd => Some(true),
            Self::Cut | Self::SmoothCut => Some(false),
            Self::Off | Self::CutPipe | Self::Grab | Self::Pinch | Self::Expand => None,
        }
    }

    /// The edit op, with the smooth radius derived from the brush and the
    /// smoothness fraction (the native viewer's `% of r`).
    fn op(self, radius: f64, smoothness: f64) -> Option<EditOp> {
        let blend = radius * smoothness;
        Some(match self {
            Self::Off | Self::CutPipe | Self::Grab | Self::Pinch | Self::Expand => return None,
            Self::Add => EditOp::Union,
            Self::Cut => EditOp::Subtract,
            Self::SmoothAdd if blend > 0.0 => EditOp::SmoothUnion { k: blend },
            Self::SmoothAdd => EditOp::Union,
            Self::SmoothCut if blend > 0.0 => EditOp::SmoothSubtract { k: blend },
            Self::SmoothCut => EditOp::Subtract,
        })
    }

    fn swapped(self) -> Self {
        match self {
            Self::Add => Self::Cut,
            Self::Cut => Self::Add,
            Self::SmoothAdd => Self::SmoothCut,
            Self::SmoothCut => Self::SmoothAdd,
            Self::Off | Self::CutPipe => Self::Cut,
            Self::Grab => Self::Grab,
            Self::Pinch => Self::Expand,
            Self::Expand => Self::Pinch,
        }
    }

    fn smooth_toggle_target(self) -> Self {
        match self {
            Self::Add | Self::SmoothAdd => Self::SmoothCut,
            _ => Self::SmoothAdd,
        }
    }
}

struct BrushStamp {
    op: EditOp,
    node: Node,
    perf_start: Option<f64>,
    pointer_timestamp: Option<f64>,
    material: Option<Material>,
}

/// A surface deformation is independent of the CSG history. The snapshots
/// are shared by undo and redo, including any consolidated lattice bricks.
struct DeformationStroke {
    before: DeformationState,
    after: DeformationState,
}

/// One sculpt undo step: a single sphere dab or a whole deformation gesture.
enum SculptStroke {
    Local(String),
    Model(sdf_core::model::Model),
    Dab { handle: EditHandle },
    Deformation(DeformationStroke),
}

/// A dab removed by undo retains its node and material until redo.
enum SculptRedo {
    Local(String, sdf_core::model::LocalEdit),
    Model(sdf_core::model::Model),
    Dab {
        edit: (EditOp, Node, Option<MaterialId>),
    },
    Deformation(DeformationStroke),
}

#[derive(Clone, Copy)]
enum SculptHistoryAction {
    Undo,
    Redo,
}

/// The camera and canvas mapping a stroke was started with. Screen samples are
/// interpreted with this view even if the camera changes before the stroke ends.
#[derive(Clone, Copy)]
struct SculptView {
    camera: Camera,
    output: ViewOutput,
    canvas: (f64, f64),
}

/// The ring and dabs share the surface captured at press so they don't
/// climb the new clay being added during this drag.
struct SculptDabStroke {
    path: dab::StrokePath,
    moving_until: Option<Instant>,
    // Only the baked document changes at release. The display accumulates
    // these exact same stamps against the immutable press revision.
    batch: Option<Vec<BrushStamp>>,
    base: RevisionRef,
    symmetry: Symmetry,
    pacing: PreviewPacing,
}

/// A ray includes the camera and pixel mapping. Match the actual snapshot
/// as revision numbers can repeat across rebuilds. Cache misses as well.
#[derive(Default)]
struct SculptPicker {
    revision: Weak<SceneRevision>,
    ray: Option<Ray>,
    hit: Option<(f64, Vec3)>,
    reused: bool,
}

impl SculptPicker {
    fn trace(&mut self, revision: &RevisionRef, ray: Ray) -> Option<(f64, Vec3)> {
        self.reused = self.revision.as_ptr() == Arc::as_ptr(revision) && self.ray == Some(ray);
        if !self.reused {
            self.hit = revision.trace_sculpt(&ray);
            self.revision = Arc::downgrade(revision);
            self.ray = Some(ray);
        }
        self.hit
    }
}

/// The gesture's fixed drag plane and press snapshot. Pointer movement is an
/// absolute displacement in that plane, so intermediate samples can be dropped.
struct ActiveDeformation {
    tool: EditTool,
    symmetry: Symmetry,
    centre: Vec3,
    normal: Vec3,
    radius: f64,
    radius_px: f64,
    strength: f64,
    right: Vec3,
    up: Vec3,
    press: (f64, f64),
    target: (f64, f64),
    target_timestamp: Option<f64>,
    released: bool,
    volume_preview: bool,
    last_warp: Option<Warp>,
    last_preview: Option<(u64, Instant)>,
    pacing: PreviewPacing,
    stroke: DeformationStroke,
}

/// One captured volume can outlive its gesture through the authored revision's
/// fine refill. The uniform warp is independent of the session's applied warp.
#[derive(Default)]
struct SculptVolumePreview {
    displayed_warp: Option<Warp>,
    update_id: u64,
    commit_revision: Option<u64>,
}

struct GrabHover {
    point: Vec3,
    radius: f64,
    symmetry: Symmetry,
    since: Instant,
    requested: bool,
}

impl ActiveDeformation {
    /// A previous commit, undo or dab can still be draining when the next
    /// gesture starts. Only accelerate this gesture's own preview revision.
    fn preview_budget_ms(&self, renderer: &ClipmapRenderer, started: Instant) -> Option<f64> {
        let (number, _) = self.last_preview?;
        let stream = renderer.stream()?;
        let revision = stream
            .pending_revision()
            .or_else(|| stream.next_queued_revision())?;
        (!self.released && revision.number == number).then(|| {
            self.pacing
                .plan_budget_ms(started.elapsed().as_secs_f64() * 1000.0)
        })
    }

    /// Return the brush centre offset and effective radius in CSS pixels.
    /// Widen long grabs to keep the inverse map smooth without letting the
    /// grabbed point slip behind the ring. Limit the total pull to one radius.
    fn grab_drag(&self) -> (f64, f64, f64) {
        let dx = self.target.0 - self.press.0;
        let dy = self.target.1 - self.press.1;
        let distance = dx.hypot(dy);
        let scale = self.strength * self.radius_px / distance.max(self.radius_px);
        let radius = self.radius_px.max(distance * scale / MAX_GRAB_FRACTION);
        (dx * scale, dy * scale, radius)
    }

    fn warp(&self) -> Option<Warp> {
        let distance = (self.target.0 - self.press.0).hypot(self.target.1 - self.press.1);
        if distance < 0.5 {
            return None;
        }
        match self.tool {
            EditTool::Grab => {
                let (dx, dy, radius) = self.grab_drag();
                let metres_per_pixel = self.radius / self.radius_px;
                let delta = (self.right * dx - self.up * dy) * metres_per_pixel;
                Warp::grab(self.centre + delta, radius * metres_per_pixel, delta)
                    .and_then(|warp| warp.with_symmetry(self.symmetry))
            }
            EditTool::Pinch | EditTool::Expand => {
                let sign = if self.tool == EditTool::Pinch {
                    1.0
                } else {
                    -1.0
                };
                let travel = (2.0 * distance / self.radius_px).min(1.0);
                let strength = sign * MAX_PINCH_STRENGTH * self.strength * travel;
                Warp::pinch(self.centre, self.radius, self.normal, strength)
                    .and_then(|warp| warp.with_symmetry(self.symmetry))
            }
            _ => None,
        }
    }
}

/// Inputs to the shaded sculpt image in the renderer's persistent color texture.
/// A stream step can change atlas contents even at the same revision, so it
/// invalidates this key separately, including when it runs between frames.
#[derive(PartialEq)]
struct SculptTrace {
    camera: Camera,
    aspect: f64,
    extent: (u32, u32),
    revision: u64,
    shadows: bool,
}

struct App {
    project: projects::ProjectState,
    self_ref: std::rc::Weak<RefCell<App>>,
    next_frame_at: Option<Instant>,
    gpu: Gpu,
    canvas: &'static HtmlCanvasElement,
    hud: Hud,
    input: Rc<RefCell<Input>>,
    renderer: Option<ClipmapRenderer>,
    sculpt_trace: Option<SculptTrace>,
    camera: OrbitCamera,
    player: Option<PlayerPhysics>,
    scene_field: Option<Node>,
    home: OrbitCamera,
    bounds: Aabb,
    scene: SceneId,
    quality: usize,
    debug: DebugView,
    normals: ClipmapNormalSource,
    shadows: bool,
    fly_speed: Option<f64>,
    pose_name: Option<String>,
    landing_index: usize,
    details: String,
    status: String,
    build_ms: f64,
    last: Instant,
    last_present: Option<Instant>,
    last_hud: Instant,
    frame_ms: f64,
    interval_ms: f64,
    max_frame_ms: f64,
    stream_ms: f64,
    render_ms: f64,
    present_ms: f64,
    queue_ms: f64,
    stream_enabled: bool,
    autopilot: f64,
    actors: Option<ActorDemo>,
    shooter: Shooter,
    stream_budget: Option<usize>,
    refinement_pacing: PreviewPacing,
    camera_work_pending: bool,
    turn_quality_enabled: bool,
    turn_quality_until: Option<Instant>,
    navigation_until: Option<Instant>,
    navigation_resolution: preview_pacing::NavigationResolution,
    edit_worker_url: Option<String>,
    edit_worker: Option<BrowserEditWorker>,
    perf: Option<Perf>,
    stream_fence: Option<StreamFence>,
    session: Option<EditSession>,
    edit_tool: EditTool,
    last_edit_tool: EditTool,
    tool_before_cut_pipe: EditTool,
    brush: f64,
    smoothness: f64,
    /// Add/cut dab strength in the sculpt workspace; 1.0 is a full hemisphere.
    /// Defaults to half strength so dabs start shallow.
    brush_strength: f64,
    deformation_strength: f64,
    symmetry: symmetry::Settings,
    /// 0 = inherit; 1.. = index into `EDITOR_MATERIAL_PRESETS`; the custom
    /// material is the value after the presets.
    material_preset: usize,
    custom_material: Material,
    next_spray: Option<Instant>,
    batch_strokes: bool,
    wait_for_stroke_edit: bool,
    pending_stamps: Vec<BrushStamp>,
    /// A sculpt gesture that started on the surface keeps ownership of the
    /// pointer until release; one that missed falls back to orbiting.
    sculpt_stroke: bool,
    /// Projected brush radius at the last sculpt dab. This sets the screen
    /// spacing between dabs along a drag.
    sculpt_radius_px: f64,
    /// Last pointer position that placed an additive/subtractive sculpt dab.
    sculpt_last_stamp: Option<(f64, f64)>,
    sculpt_dabs: Option<SculptDabStroke>,
    live_dabs: bool,
    dab_inputs: Vec<f64>,
    sculpt_picker: SculptPicker,
    pre_refine_grab: bool,
    grab_hover: Option<GrabHover>,
    /// Surface point an orbit drag swings around, picked from its press ray.
    orbit_pivot: Option<Vec3>,
    sculpt_deformation: Option<ActiveDeformation>,
    sculpt_volume_enabled: bool,
    adaptive_sculpt_edits: bool,
    sculpt_edit_min_cells: Option<usize>,
    lod: lod::Settings,
    pending_lod: Option<lod::Settings>,
    lod_last_activity: Instant,
    lod_hold: bool,
    lod_distance_hold: u32,
    lod_surface_distance: Option<f64>,
    deformation_hold: bool,
    lod_focus_picker: SculptPicker,
    sculpt_volume: Option<SculptVolumePreview>,
    sculpt_volume_sequence: u64,
    /// Drop pointer samples while a deformation preview is in flight and,
    /// outside a fine-region hold, while its fine refill is pending. A release
    /// commit always bypasses this throttle.
    deform_preview_throttle: bool,
    /// Hold finest-region refill for a deformation gesture so repeated coarse
    /// previews do not keep rebaking the finest level. Cleared on release.
    hold_l0_until_release: bool,
    /// With L0 held, only a backlog at a coarser level imposes this delay.
    deform_preview_interval: Duration,
    sculpt_events: VecDeque<SculptEvent>,
    sculpt_history_actions: VecDeque<SculptHistoryAction>,
    sculpt_strokes: Vec<SculptStroke>,
    sculpt_redo: Vec<SculptRedo>,
    last_brush_miss: Option<(u64, sdf_core::Ray)>,
    baked_edits: usize,
    pointer_locked: bool,
    last_camera: Camera,
    last_output: ViewOutput,
    started: bool,
    pending_scene: Option<SceneId>,
    pending_quality: Option<usize>,
    defer: u32,
    streaming: bool,
    frame_count: u64,
    built: bool,
}

impl App {
    fn new(
        gpu: Gpu,
        canvas: &'static HtmlCanvasElement,
        document: Document,
        hud: Hud,
        edit_worker_url: Option<String>,
        normals: ClipmapNormalSource,
    ) -> Result<Self, JsValue> {
        let scene = input::query_param("scene")
            .and_then(|name| SceneId::from_name(&name))
            .unwrap_or_else(scenes::default_scene);
        let quality = input::query_param("quality")
            .and_then(|value| {
                QUALITIES
                    .iter()
                    .position(|quality| quality.short == value || quality.label == value)
            })
            .unwrap_or(DEFAULT_QUALITY);
        let debug = input::query_param("debug")
            .and_then(|name| DebugView::from_name(&name))
            .unwrap_or(DebugView::Shaded);
        let shadows = input::query_param("shadows").as_deref() != Some("0");
        let pose_name = input::query_param("pose");
        let autopilot = input::query_param("autopilot")
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|speed| speed.is_finite() && *speed > 0.0)
            .unwrap_or(0.0);
        let walking = autopilot == 0.0
            && !matches!(
                scene,
                SceneId::MeshCsg(_) | SceneId::CakeMesh | SceneId::Materials
            )
            && !scene.is_sculpt();
        let input = Rc::new(RefCell::new(Input::new(walking)));
        input.borrow_mut().set_sculpt_mode(scene.is_sculpt());
        web_sys::console::log_1(&JsValue::from_str("SDF World: press H to toggle the UI."));

        populate_scene_select(&document, &hud.scene_select)?;
        populate_quality_select(&document, &hud.quality_select)?;
        populate_quality_select(&document, &hud.sculpt_m_quality)?;
        for (index, landing) in three_uprights::LANDINGS.iter().enumerate() {
            let option = document
                .create_element("option")?
                .dyn_into::<web_sys::HtmlOptionElement>()?;
            option.set_value(&index.to_string());
            option.set_text(landing.label);
            hud.landing_select.append_child(&option)?;
        }
        hud.sync_scene_selects(scene);
        hud.quality_select.set_value(&quality.to_string());
        hud.sculpt_m_quality.set_value(&quality.to_string());
        hud.shadows.set_checked(shadows);
        hud.sculpt_m_shadows.set_checked(shadows);

        let lod = lod::Settings::from_query();
        hud.lod.sync(lod);
        wire_controls(&hud, &input);

        let now = Instant::now();
        let perf = Perf::from_query();
        let stream_fence = (input::query_param("perf_pacing").as_deref() != Some("0"))
            .then(|| StreamFence::new(&gpu.device));
        let batch_strokes = input::query_param("perf_batch_strokes").as_deref() == Some("1");
        let material_preset = input::query_param("material")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0)
            .min(MATERIAL_CUSTOM);
        let deform_preview_interval = Duration::from_secs_f64(
            input::query_param("perf_deform_preview_interval_ms")
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|ms| ms.is_finite() && *ms >= 0.0)
                .unwrap_or(DEFAULT_HELD_DEFORM_PREVIEW_INTERVAL_MS)
                / 1000.0,
        );
        Ok(Self {
            project: projects::ProjectState::default(),
            self_ref: std::rc::Weak::new(),
            next_frame_at: None,
            gpu,
            canvas,
            hud,
            input,
            renderer: None,
            sculpt_trace: None,
            camera: OrbitCamera::default(),
            player: None,
            scene_field: None,
            home: OrbitCamera::default(),
            bounds: Aabb::empty(),
            scene,
            quality,
            debug,
            normals,
            shadows,
            fly_speed: None,
            pose_name,
            landing_index: 0,
            details: String::new(),
            status: "Loading…".into(),
            build_ms: 0.0,
            last: now,
            last_present: None,
            last_hud: now,
            frame_ms: 16.7,
            interval_ms: 16.7,
            max_frame_ms: 0.0,
            stream_ms: 0.0,
            render_ms: 0.0,
            present_ms: 0.0,
            queue_ms: 0.0,
            stream_enabled: input::query_param("stream").as_deref() != Some("0"),
            autopilot,
            actors: ActorDemo::from_query(now),
            shooter: Shooter::new(),
            stream_budget: input::query_param("stream_budget")
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|budget| *budget > 0),
            refinement_pacing: PreviewPacing::default(),
            camera_work_pending: false,
            turn_quality_enabled: input::query_param("perf_turn_scale").as_deref() != Some("0"),
            turn_quality_until: None,
            navigation_until: None,
            navigation_resolution: Default::default(),
            edit_worker_url,
            edit_worker: None,
            perf,
            stream_fence,
            session: None,
            edit_tool: EditTool::SmoothCut,
            last_edit_tool: EditTool::SmoothCut,
            tool_before_cut_pipe: EditTool::Off,
            brush: 0.5,
            smoothness: 0.8,
            brush_strength: 0.5,
            deformation_strength: 1.0,
            symmetry: symmetry::Settings::default(),
            material_preset,
            custom_material: DEFAULT_CUSTOM_MATERIAL,
            next_spray: None,
            batch_strokes,
            wait_for_stroke_edit: !batch_strokes
                && input::query_param("perf_stroke_wait").as_deref() != Some("0"),
            pending_stamps: Vec::new(),
            sculpt_stroke: false,
            sculpt_radius_px: 0.0,
            sculpt_last_stamp: None,
            sculpt_dabs: None,
            live_dabs: input::query_param("perf_live_dabs").as_deref() != Some("0"),
            dab_inputs: Vec::new(),
            sculpt_picker: SculptPicker::default(),
            pre_refine_grab: input::query_param("lod_pregrab").as_deref() != Some("0"),
            grab_hover: None,
            orbit_pivot: None,
            sculpt_deformation: None,
            adaptive_sculpt_edits: false,
            sculpt_edit_min_cells: None,
            lod,
            pending_lod: None,
            lod_last_activity: now,
            lod_hold: false,
            lod_distance_hold: 0,
            lod_surface_distance: None,
            deformation_hold: false,
            lod_focus_picker: SculptPicker::default(),
            sculpt_volume_enabled: input::query_param("sculpt_preview").as_deref()
                != Some("adaptive"),
            sculpt_volume: None,
            sculpt_volume_sequence: 0,
            deform_preview_throttle: input::query_param("perf_deform_preview_throttle").as_deref()
                != Some("0"),
            hold_l0_until_release: input::query_param("perf_hold_l0_until_release").as_deref()
                != Some("0"),
            deform_preview_interval,
            sculpt_events: VecDeque::new(),
            sculpt_history_actions: VecDeque::new(),
            sculpt_strokes: Vec::new(),
            sculpt_redo: Vec::new(),
            last_brush_miss: None,
            baked_edits: 0,
            pointer_locked: false,
            last_camera: Camera::default(),
            last_output: ViewOutput::for_canvas(&QUALITIES[quality], canvas, scene.is_sculpt()),
            started: false,
            pending_scene: None,
            pending_quality: None,
            defer: 0,
            streaming: false,
            frame_count: 0,
            built: false,
        })
    }

    fn quality_dims(&self, quality: usize) -> (u32, u32) {
        let quality = QUALITIES
            .get(quality)
            .unwrap_or(&QUALITIES[DEFAULT_QUALITY]);
        (quality.width, quality.height)
    }

    fn spawn_walking_player(&mut self) -> bool {
        let (Some(_), SceneId::Example(name)) = (&self.player, self.scene) else {
            return false;
        };
        let Some(pose) = example_walk_pose(name) else {
            return false;
        };
        self.camera.look_from(pose.eye, pose.target);
        true
    }

    fn is_three_uprights(&self) -> bool {
        self.scene == SceneId::Example(three_uprights::NAME)
    }

    fn is_sculpt(&self) -> bool {
        self.scene.is_sculpt()
    }

    fn place_landing(&mut self, index: usize) {
        let landing = &three_uprights::LANDINGS[index];
        self.landing_index = index;
        self.camera.orientation = landing.orientation;
        self.camera.fov_y = 57.0_f64.to_radians();
        self.camera.look_from(landing.eye(), landing.target);
        if self.player.is_some() {
            self.player = Some(PlayerPhysics::with_orientation(landing.orientation));
        }
        self.hud.landing_select.set_value(&index.to_string());
        self.turn_quality_until = None;
    }

    fn frame(&mut self) -> bool {
        let now = Instant::now();
        let frame = self.input.borrow_mut().take_frame();
        if !self.started && frame.started {
            self.started = true;
            self.last = now;
            self.hud.set_overlay(false, "");
            self.hud
                .landing_controls
                .set_hidden(!self.is_three_uprights());
        }
        let raw_dt = now.saturating_duration_since(self.last).as_secs_f64();
        let dt = raw_dt.min(0.1);
        self.last = now;
        self.interval_ms = raw_dt * 1000.0;
        let frame_started = Instant::now();
        self.stream_ms = 0.0;
        self.queue_ms = 0.0;

        let output =
            ViewOutput::for_canvas(&QUALITIES[self.quality], self.canvas, self.is_sculpt());
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.set_presentation_aspect(output.aspect);
        }
        if let Some(renderer) = self
            .renderer
            .as_ref()
            .filter(|renderer| renderer.gpu_timers_enabled() && self.gpu.can_present())
        {
            renderer.begin_gpu_frame(self.frame_count + 1, renderer.revision_number());
        }
        if !self.started {
            if frame.pointer_lock_error {
                self.hud
                    .show_start("Pointer capture was blocked. Click Start to try again.");
            }
            return self.present_scene(frame_started, output);
        }
        if frame.toggle_ui {
            let hide = if self.is_sculpt() {
                !self.hud.sculpt_ui.hidden()
            } else {
                !self.hud.viewer_ui.hidden()
            };
            self.hud.viewer_ui.set_hidden(hide);
            self.hud.sculpt_ui.set_hidden(hide);
        }
        if frame.scene_request.is_some() || frame.quality_request.is_some() {
            if let Some(index) = frame.scene_request {
                if let Some(entry) = scenes::catalog().get(index) {
                    if entry.id != self.scene {
                        self.pending_scene = Some(entry.id);
                    }
                }
            }
            if let Some(index) = frame.quality_request {
                if index != self.quality {
                    self.pending_quality = Some(index);
                }
            }
            if self.pending_scene.is_some() || self.pending_quality.is_some() {
                self.pending_lod = None;
                self.hud.lod.sync(self.lod);
                let label = self.pending_scene.unwrap_or(self.scene).label();
                self.hud.set_overlay(
                    true,
                    &format!("Building {label}…\nBaking the clipmap atlas on the GPU."),
                );
                // Give the browser one frame to paint the overlay before the
                // synchronous scene plan + bake.
                self.defer = 1;
                return true;
            }
        }

        if self.defer > 0 {
            self.defer -= 1;
            if self.defer == 0 {
                if let Some(settings) = self.pending_lod.take() {
                    self.rebuild_lod(settings, now);
                    return true;
                }
                self.hud.set_overlay(
                    true,
                    &format!(
                        "Building {}…",
                        self.pending_scene.unwrap_or(self.scene).label()
                    ),
                );
                if let Err(error) = self.rebuild(false) {
                    self.fail(&error);
                    return false;
                }
            }
            return true;
        }

        if let Some(settings) = frame.lod_request {
            self.pending_lod = Some(settings);
        }
        // Set the hold before admitting any brush revisions in this frame.
        let sculpt_input = frame.brush_held.is_some()
            || !frame.sculpt_events.is_empty()
            || frame.undo
            || frame.redo;
        if !sculpt_input && self.pending_lod.is_some() && self.apply_lod_request(now) {
            return true;
        }
        self.update_idle_lod(now, sculpt_input);

        if let Some(index) = frame.edit_mode_request {
            if let Some(tool) = EditTool::from_index(index as usize) {
                self.set_edit_tool(tool);
            }
        }
        if let Some(add) = frame.brush_add_request {
            let current = self.edit_tool.adds_material();
            if self.is_sculpt() {
                if current != Some(add) {
                    self.set_edit_tool(if add {
                        EditTool::SmoothAdd
                    } else {
                        EditTool::SmoothCut
                    });
                }
            } else if current.is_some_and(|current| current != add) {
                self.set_edit_tool(self.edit_tool.swapped());
            }
        }
        if frame.edit_toggle {
            self.toggle_edit();
        }
        if frame.edit_swap {
            let next = self.edit_tool.swapped();
            self.set_edit_tool(next);
        }
        if frame.cut_pipe_toggle {
            let next = match self.edit_tool {
                EditTool::CutPipe if self.session.is_some() => self.tool_before_cut_pipe,
                EditTool::CutPipe => EditTool::Off,
                _ => EditTool::CutPipe,
            };
            self.set_edit_tool(next);
        }
        if frame.smooth_brush_toggle {
            self.set_edit_tool(self.edit_tool.smooth_toggle_target());
        }
        if frame.shoot {
            self.fire_shot(frame.cursor);
        }
        for &position in &frame.tap_shots {
            self.fire_shot(Some(position));
        }
        if let Some(radius) = frame.brush_request {
            let maximum = if self.is_sculpt() { 0.8 } else { 8.0 };
            self.brush = radius.clamp(0.05, maximum);
            self.status = format!("brush radius {:.2} m", self.brush_radius());
        }
        if let Some(preset) = frame.brush_preset {
            self.set_brush_preset(preset);
        }
        if let Some(smoothness) = frame.smoothness_request {
            self.smoothness = smoothness.clamp(0.0, 1.0);
            self.status = format!("smoothness {:.0}%", self.smoothness * 100.0);
        }
        if let Some(strength) = frame.deformation_strength_request {
            self.deformation_strength = strength.clamp(0.1, 1.0);
        }
        if let Some(strength) = frame.brush_strength_request {
            self.brush_strength = strength.clamp(0.1, 1.0);
        }
        if self.is_sculpt() && !frame.symmetry_actions.is_empty() {
            for action in &frame.symmetry_actions {
                self.symmetry.apply(*action);
            }
            self.project.changes += 1;
            self.sync_symmetry_ui();
            self.prepare_symmetry_preview();
        }
        if let Some(preset) = frame.material_request {
            self.material_preset = preset.min(MATERIAL_CUSTOM);
            self.status = if self.material_preset == 0 {
                "new edits inherit the scene material".into()
            } else if self.material_preset == MATERIAL_CUSTOM {
                "new additive edits use the custom material".into()
            } else {
                format!(
                    "new additive edits use {}",
                    sdf_core::EDITOR_MATERIAL_PRESETS[self.material_preset - 1].0
                )
            };
            self.sync_material_ui();
        }
        if let Some(colour) = frame.material_color_request {
            self.edit_custom_material(|material| material.albedo = colour);
            self.sync_material_ui();
        }
        if let Some(metalness) = frame.material_metalness_request {
            self.edit_custom_material(|material| material.metalness = metalness as f32);
            self.sync_material_ui();
        }
        if let Some(roughness) = frame.material_roughness_request {
            self.edit_custom_material(|material| material.roughness = roughness as f32);
            self.sync_material_ui();
        }
        if frame.brush_minus {
            self.step_brush(false);
        }
        if frame.brush_plus {
            self.step_brush(true);
        }
        if !self.is_sculpt() && frame.undo {
            self.undo_edit();
        }
        if let Some(shadows) = frame.shadows_request {
            self.shadows = shadows;
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.set_shadows(shadows);
            }
        }

        let mut moved = output.aspect != self.last_output.aspect;
        let before_turn = (self.turn_quality_enabled
            && (frame.look.is_some()
                || frame
                    .drag
                    .is_some_and(|(mode, _, _)| mode == input::DragMode::Orbit)))
        .then(|| self.camera.forward());
        if frame.walking != self.player.is_some() {
            self.player = frame
                .walking
                .then(|| PlayerPhysics::with_orientation(self.camera.orientation));
            moved |= self.spawn_walking_player();
        }
        if frame.pointer_lock_error {
            self.status = "pointer lock was refused by the browser".into();
        }
        if let Some((dx, dy)) = frame.look {
            self.camera.look(dx, dy);
            if let Some(perf) = self.perf.as_ref() {
                let now = perf.now();
                perf.span(
                    "look",
                    now,
                    now,
                    &[
                        ("frame", (self.frame_count + 1) as f64),
                        ("dx", dx),
                        ("dy", dy),
                    ],
                );
            }
            moved = true;
        }
        if frame.pointer_locked != self.pointer_locked {
            self.pointer_locked = frame.pointer_locked;
            self.refresh_cursor();
            self.status = if self.pointer_locked {
                "pointer locked · move to look · F or Esc releases".into()
            } else {
                "pointer released".into()
            };
        }
        // A surface stroke owns the pointer through its release. Otherwise the
        // final pointer-move delta can arrive after the up event and snap the
        // camera by that leftover orbit amount.
        let stroke_owns_pointer = if self.is_sculpt() {
            // Queue history before consuming pointer events so a new press
            // cannot start a stroke ahead of an undo/redo waiting for the
            // stream queue.
            if frame.undo {
                self.sculpt_history_actions
                    .push_back(SculptHistoryAction::Undo);
            }
            if frame.redo {
                self.sculpt_history_actions
                    .push_back(SculptHistoryAction::Redo);
            }
            let owns_pointer = self.paint_sculpt(&frame, now);
            self.apply_sculpt_history_actions();
            owns_pointer
        } else {
            self.paint_brush(&frame, now);
            false
        };
        // An orbit drag picks its pivot once, at the press: the surface point
        // under the cursor then stays under it for the whole drag. A miss (or
        // no scene to trace) keeps the turntable pivot around the target.
        if let Some((x, y)) = frame.orbit_begin {
            self.orbit_pivot = self.orbit_pivot_at(x, y);
        }
        if let Some((mode, dx, dy)) = frame.drag {
            if dx != 0.0 || dy != 0.0 {
                match (mode, frame.walking) {
                    (input::DragMode::Orbit, _) if stroke_owns_pointer => {}
                    (input::DragMode::Orbit, true) => self.camera.look(dx, dy),
                    (input::DragMode::Orbit, false) => self.camera.orbit(dx, dy, self.orbit_pivot),
                    (input::DragMode::Pan, false) => {
                        self.camera.pan(dx, dy, frame.viewport_height.max(1.0));
                    }
                    (input::DragMode::Pan, true) => {}
                }
                if !stroke_owns_pointer {
                    moved |= mode == input::DragMode::Orbit || !frame.walking;
                }
            }
        }
        if frame.orbit_end {
            self.orbit_pivot = None;
        }
        if let Some(before) = before_turn {
            let threshold = FAST_TURN_DEGREES_PER_SECOND.to_radians() * dt.max(0.001);
            if before.dot(self.camera.forward()) < threshold.cos() {
                self.turn_quality_until = Some(now + TURN_QUALITY_HOLD);
            }
        }
        if frame.scroll != 0.0 && !frame.walking {
            self.camera.zoom(frame.scroll);
            moved = true;
        }
        if let Some((dx, dy)) = frame.two_finger_orbit {
            if self.is_sculpt() {
                // Two fingers have no cursor ray, so this orbit keeps the
                // turntable pivot around the target.
                self.camera.orbit(dx, dy, None);
                moved = true;
            }
        }
        if let Some((dx, dy)) = frame.three_finger_pan {
            if self.is_sculpt() {
                self.camera.pan(dx, dy, frame.viewport_height.max(1.0));
                moved = true;
            }
        }
        if frame.pinch_pixels != 0.0 && frame.viewport_height > 0.0 {
            if self.is_sculpt() {
                // Sculpt zoom keeps the subject centred instead of flying the
                // camera through it.
                let factor =
                    (-frame.pinch_pixels / frame.viewport_height * PINCH_TRAVEL_SCALE).exp();
                self.camera.distance = (self.camera.distance * factor).clamp(0.05, 2000.0);
            } else {
                let travel = frame.pinch_pixels / frame.viewport_height
                    * self.camera.distance
                    * PINCH_TRAVEL_SCALE;
                self.camera.translate(travel, 0.0, 0.0);
            }
            moved = true;
        }
        if self.autopilot > 0.0 && !frame.walking {
            self.camera.translate(self.autopilot * dt, 0.0, 0.0);
            moved = true;
        }
        if let Some(player) = self.player.as_mut() {
            let published = self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::published_revision);
            if let Some(scene) = published
                .map(|revision| &revision.scene)
                .or(self.scene_field.as_ref())
            {
                let pipe = (self.edit_tool == EditTool::CutPipe).then(|| {
                    CutPipe::from_camera_with_up(&self.camera.to_camera(), true, self.camera.up())
                });
                let translation = player.advance_with_pipe(
                    self.camera.eye(),
                    self.camera.yaw,
                    [frame.forward, frame.right],
                    frame.jump,
                    dt,
                    scene,
                    pipe,
                );
                self.camera.target += translation;
                moved |= translation != Vec3::ZERO;
            }
        } else if frame.forward != 0.0 || frame.right != 0.0 || frame.up != 0.0 {
            let mut speed = self.fly_speed.unwrap_or(self.camera.distance * 1.5);
            if frame.fast {
                speed *= 4.0;
            } else if frame.slow {
                speed *= 0.25;
            }
            let step = speed * dt;
            self.camera
                .translate(frame.forward * step, frame.right * step, frame.up * step);
            moved = true;
        }
        if !self.shooter.is_empty() {
            // The published scene carries every committed brush edit; use the
            // same field the player walks on. Its number wakes sleeping balls
            // so a cut under a settled ball can still drop it.
            let published = self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::published_revision);
            let scene = published
                .map(|revision| &revision.scene)
                .or(self.scene_field.as_ref());
            let revision = published.map_or(0, |revision| revision.number);
            if let Some(scene) = scene {
                self.shooter.step(dt, scene, revision);
            }
        }
        if self.is_three_uprights() {
            let landing = frame
                .landing_request
                .filter(|&index| index < three_uprights::LANDINGS.len())
                .or_else(|| {
                    frame
                        .next_landing
                        .then_some((self.landing_index + 1) % three_uprights::LANDINGS.len())
                });
            if frame.frame_scene {
                self.place_landing(0);
                self.input.borrow_mut().enter_flight();
                self.player = None;
                self.camera.frame(self.bounds);
                moved = true;
            } else if frame.reset_camera {
                self.place_landing(0);
                moved = true;
            } else if let Some(index) = landing {
                self.place_landing(index);
                moved = true;
            } else if self.player.is_some() && !self.bounds.expand(2.5).contains(self.camera.eye())
            {
                self.place_landing(self.landing_index);
                moved = true;
            }
        } else if frame.reset_camera || frame.frame_scene {
            self.turn_quality_until = None;
            self.camera = self.home;
            if frame.frame_scene {
                self.camera.frame(self.bounds);
            } else {
                self.spawn_walking_player();
            }
            if let Some(player) = self.player.as_mut() {
                *player = PlayerPhysics::default();
            }
            moved = true;
        }
        if frame.lod_level_toggle {
            self.debug = if self.debug == DebugView::Level {
                DebugView::Shaded
            } else {
                DebugView::Level
            };
            self.status = format!("debug view: {}", self.debug.label());
        }
        if frame.cycle_debug {
            let views = DebugView::ALL;
            let index = views
                .iter()
                .position(|view| *view == self.debug)
                .unwrap_or(0);
            self.debug = views[(index + 1) % views.len()];
            self.status = format!("debug view: {}", self.debug.label());
        }
        if moved && self.is_sculpt() {
            self.project.changes += 1;
        }
        let sculpt_busy = self.sculpt_stroke
            || self.sculpt_deformation.is_some()
            || !self.sculpt_events.is_empty()
            || !self.sculpt_history_actions.is_empty()
            || self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::stream)
                .is_some_and(|stream| {
                    stream.pending_revision().is_some() || stream.queued_revisions() > 0
                });
        self.update_idle_lod(now, moved || sculpt_input || sculpt_busy);
        // Drain pending work even after camera motion stops.
        let stream_working = self
            .renderer
            .as_ref()
            .and_then(ClipmapRenderer::stream)
            .is_some_and(|stream| stream.has_pending_work() || stream.queued_revisions() > 0);
        // A model bake can take longer than a display frame even for a
        // handful of bricks. Keep the published stack and any live pose
        // visible during navigation, including gaps between input events.
        // Leave brush transactions and large-world streaming on their own
        // schedules. Never lose the last focus change on pointer release.
        let model_work = self.is_sculpt()
            && self.project.model.is_some()
            && (!sculpt_busy || self.project.pending_base.is_some());
        if !model_work {
            self.navigation_until = None;
        } else if moved && self.autopilot == 0. {
            self.navigation_until = Some(now + TURN_QUALITY_HOLD);
            self.camera_work_pending = true;
        }
        let wait_for_slot = model_work || (!moved && !sculpt_busy);
        let pause_refill = self.is_sculpt()
            && (self.navigating()
                || (!moved && self.live_volume_preview())
                || (wait_for_slot && !self.gpu.can_present()));
        if self.streaming && !pause_refill && (moved || stream_working || self.camera_work_pending)
        {
            self.advance_stream(None);
        }
        self.sync_edit_failure();
        let presented = self.present_scene(frame_started, output);
        self.update_sculpt_cursor(moved || sculpt_busy);
        presented
    }

    /// Rebuild only once authored work has been published, so the new stream can
    /// adopt the same revision and keep the handle-based undo/redo history.
    fn apply_lod_request(&mut self, now: Instant) -> bool {
        let requested = self.pending_lod.expect("checked request");
        if !self.is_sculpt() || !self.streaming {
            self.pending_lod = None;
            self.hud
                .lod
                .status
                .set_inner_text("LOD experiments require a streaming sculpt scene.");
            self.hud.lod.sync(self.lod);
            return false;
        }
        if self.lod.same_layout(requested) {
            self.pending_lod = None;
            self.lod = requested;
            self.hud.lod.sync(requested);
            self.lod_last_activity = now;
            self.update_idle_lod(now, false);
            self.hud.lod.status.set_inner_text("Settings applied.");
            return false;
        }
        let editing = self.sculpt_stroke
            || self.sculpt_deformation.is_some()
            || self.sculpt_volume.is_some()
            || !self.sculpt_events.is_empty()
            || !self.sculpt_history_actions.is_empty()
            || !self.pending_stamps.is_empty()
            || self
                .renderer
                .as_ref()
                .is_some_and(|renderer| renderer.failed_reason().is_some())
            || self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::stream)
                .is_some_and(|stream| {
                    stream.pending_revision().is_some() || stream.queued_revisions() > 0
                });
        if editing {
            self.hud
                .lod
                .status
                .set_inner_text("Waiting for the current edit to finish…");
            return false;
        }
        self.hud.lod.status.set_inner_text("Rebuilding clipmap…");
        self.hud.set_overlay(true, "Rebuilding sculpt LOD levels…");
        self.defer = 1;
        true
    }

    fn rebuild_lod(&mut self, requested: lod::Settings, now: Instant) {
        let previous = self.lod;
        self.lod = requested;
        match self.rebuild(true) {
            Ok(()) => {
                self.hud.lod.sync(requested);
                self.hud
                    .lod
                    .status
                    .set_inner_text("Settings applied. Undo history retained.");
            }
            Err(error) => {
                self.lod = previous;
                self.hud.lod.sync(previous);
                self.hud
                    .lod
                    .status
                    .set_inner_text(&format!("LOD rebuild failed: {error}"));
                self.update_idle_lod(now, false);
                self.hud.set_overlay(false, "");
            }
        }
    }

    fn update_idle_lod(&mut self, now: Instant, active: bool) {
        if active {
            self.lod_last_activity = now;
        }
        let streaming_sculpt = self.is_sculpt() && self.streaming;
        let experimental = streaming_sculpt && self.lod.extra_levels() > 0;
        let hold = experimental
            && self.lod.extra == ExtraLod::Idle
            && now.saturating_duration_since(self.lod_last_activity) < self.lod.idle_delay;
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        let distance_hold = if streaming_sculpt {
            let ray = Ray::new(self.camera.eye(), self.camera.forward());
            let hit = renderer
                .published_revision()
                .and_then(|revision| self.lod_focus_picker.trace(revision, ray));
            self.lod_surface_distance = hit.map(|(distance, _)| distance);
            let focus = self.camera.sculpt_focus(self.lod_surface_distance);
            renderer.set_stream_focus(Some(focus));
            // A published edit can move the ray hit with a stationary camera.
            // Wake the stream if the new focus needs a recenter.
            if !self.lod_focus_picker.reused
                && renderer
                    .stream()
                    .is_some_and(|stream| stream.has_deferred_camera_work(focus))
            {
                self.camera_work_pending = true;
            }
            self.lod
                .distance_held_levels(self.lod_surface_distance, self.lod_distance_hold)
        } else {
            self.lod_surface_distance = None;
            0
        };
        if hold == self.lod_hold && distance_hold == self.lod_distance_hold {
            return;
        }
        self.lod_hold = hold;
        self.lod_distance_hold = distance_hold;
        self.sculpt_trace = None;
        renderer.set_skip_finest_levels(distance_hold.max(u32::from(hold)));
        if let Some(stream) = renderer.stream_mut() {
            stream.set_distance_held_levels(distance_hold as usize);
            stream.set_hold_fine_regions(hold || self.deformation_hold);
        }
        // Schedule an unload or resume admission even with a stationary camera.
        self.camera_work_pending = true;
    }

    /// A captured volume previews the drag without mutating the scene.
    /// Pause unrelated startup and camera refills until the pointer releases.
    fn live_volume_preview(&self) -> bool {
        self.project.drag.is_some()
            || self.project.local.stroke.is_some()
            || self.live_dab_stroke()
            || self
                .sculpt_deformation
                .as_ref()
                .is_some_and(|active| active.volume_preview && !active.released)
    }

    fn refining_sculpt(&self) -> bool {
        self.streaming
            && self.is_sculpt()
            && !self.sculpt_stroke
            && !self.navigating()
            && self.project.drag.is_none()
            && (self
                .renderer
                .as_ref()
                .is_some_and(|r| r.selection_active() || r.model_patch_bounds().is_some())
                || self
                    .sculpt_volume
                    .as_ref()
                    .is_some_and(|v| v.commit_revision.is_some())
                || (self.camera_work_pending
                    && !self.lod_hold
                    && self.lod_last_activity.elapsed() >= Duration::from_millis(100)))
    }

    /// Compensate for planning time during a drag, commit or idle refill.
    fn next_preview_delay(&mut self, presented: bool) -> i32 {
        let pause = Duration::from_millis(100);
        let pacing = if self.refining_sculpt() {
            &mut self.refinement_pacing
        } else if let Some(dabs) = &mut self.sculpt_dabs {
            if self
                .next_spray
                .is_none_or(|next| self.last.saturating_duration_since(next) > pause)
            {
                return FRAME_DELAY_MS;
            }
            &mut dabs.pacing
        } else {
            let Some(active) = self.sculpt_deformation.as_mut().filter(|a| !a.released) else {
                return FRAME_DELAY_MS;
            };
            if active
                .last_preview
                .is_none_or(|(_, last)| last.elapsed() > pause)
            {
                return FRAME_DELAY_MS;
            }
            &mut active.pacing
        };
        pacing.finish_frame(self.last.elapsed().as_secs_f64() * 1000.0, presented)
    }

    /// Height in CSS pixels of the displayed (possibly letterboxed) trace.
    fn shown_view_height(&self) -> f64 {
        let output = self.last_output;
        let (width, height) = output.size;
        if output.fill_viewport {
            self.canvas.client_height() as f64
        } else {
            let scale = (self.canvas.client_width() as f64 / f64::from(width))
                .min(self.canvas.client_height() as f64 / f64::from(height));
            f64::from(height) * scale
        }
    }

    /// The authored examples use a broader deformation brush than Clay Sphere;
    /// add/subtract dabs always keep the raw brush radius.
    fn base_deformation_scale(&self) -> u32 {
        if self.scene.is_sculpt_example() { 8 } else { 1 }
    }

    /// Adaptive lattice scale: coarser spacing for larger brushes to bound
    /// consolidation cost. Targets at most ~16 samples per brush radius.
    /// Small brushes keep the base scale; large brushes get proportionally
    /// coarser lattices, reducing sample count cubically.
    fn lattice_scale(&self) -> u32 {
        let base = self.base_deformation_scale();
        let radius = self.brush_radius();
        const TARGET_SAMPLES_PER_RADIUS: f64 = 16.0;
        let needed = radius / (TARGET_SAMPLES_PER_RADIUS * DEFORM_SPACING);
        base.max(needed.ceil() as u32)
    }

    fn brush_radius(&self) -> f64 {
        if self.edit_tool.is_deformation() {
            self.brush * f64::from(self.base_deformation_scale())
        } else {
            self.brush
        }
    }

    /// Projected brush radius in CSS pixels at a world point.
    fn brush_radius_px(&self, point: Vec3) -> f64 {
        let camera = self.last_camera;
        let forward = (camera.target - camera.eye).normalize_or_zero();
        let depth = (point - camera.eye).dot(forward).max(0.01);
        let focal = self.shown_view_height() / (2.0 * (camera.fov_y * 0.5).tan()).max(1e-4);
        self.brush_radius() * focal / depth
    }

    fn active_symmetry(&self) -> Symmetry {
        self.sculpt_deformation
            .as_ref()
            .map(|active| active.symmetry)
            .or_else(|| self.project.local.stroke.as_ref().map(|s| s.symmetry))
            .or_else(|| self.sculpt_dabs.as_ref().map(|dabs| dabs.symmetry))
            .unwrap_or_else(|| self.symmetry.active())
    }

    fn prepare_symmetry_preview(&mut self) {
        let symmetry = self.symmetry.active();
        if self.is_sculpt()
            && self.edit_tool.is_deformation()
            && self.sculpt_volume_enabled
            && symmetry.enabled()
        {
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.prepare_symmetric_sculpt_volume(symmetry);
            }
        }
    }

    fn sync_symmetry_ui(&self) {
        self.hud.symmetry.sync(self.symmetry);
        self.hud.symmetry_mobile.sync(self.symmetry);
    }

    fn draw_symmetry(
        &self,
        brush: Option<(Vec3, f64)>,
        subtract: bool,
        local_hit: Option<(sdf_core::Mat4, Vec3)>,
    ) {
        let symmetry = self.active_symmetry();
        if self.is_sculpt()
            && self.started
            && !self.pointer_locked
            && !self.project.model_mode
            && !self.hud.sculpt_ui.hidden()
            && symmetry.enabled()
        {
            let mut pose = sdf_core::Mat4::IDENTITY;
            let mut bounds = self.bounds;
            let mut brush = brush;
            if let Some((_, target)) = &self.project.local.target {
                let active = self.project.local.stroke.as_ref();
                let inverse = active
                    .filter(|s| s.deform.is_some())
                    .map(|s| s.inverse)
                    .or_else(|| local_hit.map(|(inv, _)| inv))
                    .unwrap_or_else(|| target.poses[0].inverse());
                if active.is_none_or(|s| s.deform.is_none()) {
                    brush = brush.zip(local_hit).map(|((_, r), (_, p))| (p, r));
                }
                pose = inverse.inverse();
                bounds = target.solid.aabb();
            }
            self.hud.symmetry_overlay.draw(
                self.sculpt_view(),
                symmetry,
                self.symmetry.guides,
                pose,
                bounds,
                brush,
                subtract,
            );
        } else {
            self.hud.symmetry_overlay.hide();
        }
    }

    /// Draw the brush ring at the pointer, sized by the world brush radius
    /// projected at the surface under it.
    fn update_sculpt_cursor(&mut self, busy: bool) {
        if self.project.model_mode || !self.is_sculpt() || !self.started || self.pointer_locked {
            self.grab_hover = None;
            self.hud.brush_cursor.set_hidden(true);
            self.draw_symmetry(None, false, None);
            return;
        }
        let Some(mut position) = self.input.borrow().cursor() else {
            self.grab_hover = None;
            self.hud.brush_cursor.set_hidden(true);
            self.draw_symmetry(None, false, None);
            return;
        };
        let active = self
            .sculpt_deformation
            .as_ref()
            .or_else(|| self.project.local.stroke.as_ref()?.deform.as_ref());
        let trace_started = self.perf.as_ref().map(Perf::now);
        let trace_wall = Instant::now();
        let mut lipschitz = 0.0;
        let mut reused = false;
        let mut local_hit = None;
        let hit = if active.is_some() {
            None
        } else if let Some(ray) = self.pick_ray(position.0, position.1) {
            let pending = self.pending_local().map(|(r, _)| r.clone());
            let latest = self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::stream)
                .and_then(|stream| {
                    stream
                        .last_queued_revision()
                        .or_else(|| stream.pending_revision())
                        .or_else(|| stream.published_revision())
                });
            // While painting, the ring and dabs target the same press surface.
            match self
                .sculpt_dabs
                .as_ref()
                .map(|dabs| &dabs.base)
                .or(pending.as_ref())
                .or(latest)
            {
                Some(revision) => {
                    lipschitz = revision.lipschitz;
                    let hit = self.sculpt_picker.trace(revision, ray);
                    reused = self.sculpt_picker.reused;
                    hit.map(|(_, point)| point).filter(|p| {
                        self.project
                            .local
                            .target
                            .as_ref()
                            .is_none_or(|(_, target)| {
                                local_hit = target.pick(&revision.list, *p);
                                local_hit.is_some()
                            })
                    })
                }
                None => self.scene_field.as_ref().and_then(|node| {
                    lipschitz = node.lipschitz();
                    node.trace_deformed(&ray).map(|(_, point)| point)
                }),
            }
        } else {
            self.grab_hover = None;
            self.hud.brush_cursor.set_hidden(true);
            self.draw_symmetry(None, false, None);
            return;
        };
        if let (Some(perf), Some(start)) = (&self.perf, trace_started) {
            perf.span(
                "cursor-pick",
                start,
                perf.now(),
                &[
                    ("traceMs", trace_wall.elapsed().as_secs_f64() * 1000.0),
                    ("lipschitz", lipschitz),
                    ("reused", f64::from(reused)),
                    ("hit", f64::from(hit.is_some())),
                ],
            );
        }
        let camera = self.last_camera;
        let radius_px = if let Some(active) = active {
            position = active.press;
            if active.tool == EditTool::Grab {
                let (dx, dy, radius) = active.grab_drag();
                position.0 += dx;
                position.1 += dy;
                radius
            } else {
                active.radius_px
            }
        } else {
            match hit {
                Some(point) => self.brush_radius_px(point),
                None => {
                    // Off the clay, show the brush size at the look-at depth so the
                    // ring still communicates the selected size.
                    let depth = (camera.target - camera.eye).length().max(0.01);
                    let focal =
                        self.shown_view_height() / (2.0 * (camera.fov_y * 0.5).tan()).max(1e-4);
                    self.brush_radius() * focal / depth
                }
            }
        };
        let diameter = (2.0 * radius_px).clamp(5.0, 2000.0);
        let style = self.hud.brush_cursor.style();
        input::position_brush_cursor(&self.hud.brush_cursor, position);
        let _ = style.set_property("width", &format!("{diameter:.1}px"));
        let _ = style.set_property("height", &format!("{diameter:.1}px"));
        let effective = active.map_or_else(
            || {
                if self.input.borrow().alt_held() {
                    self.edit_tool.swapped()
                } else {
                    self.edit_tool
                }
            },
            |active| active.tool,
        );
        let _ = self.hud.brush_cursor.set_attribute(
            "data-operation",
            match effective {
                EditTool::Grab => "grab",
                EditTool::Pinch => "pinch",
                EditTool::Expand => "expand",
                _ if effective.adds_material() == Some(true) => "add",
                _ => "subtract",
            },
        );
        let _ = self.hud.brush_cursor.set_attribute(
            "data-surface",
            if active.is_some() || hit.is_some() {
                "1"
            } else {
                "0"
            },
        );
        self.hud.brush_cursor.set_hidden(false);
        let mirror_brush = if let Some(active) = active {
            Some(
                active
                    .warp()
                    .map_or((active.centre, active.radius), |warp| {
                        (warp.center(), warp.radius())
                    }),
            )
        } else {
            hit.map(|point| (point, self.brush_radius()))
        };
        self.draw_symmetry(
            mirror_brush,
            effective.adds_material() == Some(false),
            local_hit,
        );
        if self.pre_refine_grab
            && effective == EditTool::Grab
            && self.input.borrow().hovering()
            && !busy
            && self.sculpt_volume.is_none()
        {
            if let Some(point) = hit {
                self.warm_grab_hover(point);
                return;
            }
        }
        self.grab_hover = None;
    }

    /// Wait for a settled aim before using otherwise idle stream capacity.
    /// No extra pick and no work on the pointer-down path.
    fn warm_grab_hover(&mut self, point: Vec3) {
        let brush_radius = self.brush_radius();
        // Cover the expanded support used by the volume preview, even
        // before the direction of travel is known.
        let radius = brush_radius.max(brush_radius * self.deformation_strength / MAX_GRAB_FRACTION);
        let symmetry = self.symmetry.active();
        let Some(stream) = self.renderer.as_mut().and_then(ClipmapRenderer::stream_mut) else {
            return;
        };
        if stream.deferred_geometric_regions().is_none() {
            return;
        }
        if self.grab_hover.as_ref().is_none_or(|hover| {
            (hover.point - point).length() > brush_radius * 0.2
                || hover.radius != radius
                || hover.symmetry != symmetry
        }) {
            self.grab_hover = Some(GrabHover {
                point,
                radius,
                symmetry,
                since: Instant::now(),
                requested: false,
            });
            return;
        }
        let hover = self.grab_hover.as_mut().expect("tracked hover");
        if hover.requested
            || hover.since.elapsed() < Duration::from_millis(50)
            || self.camera_work_pending
            || !self.gpu.can_present()
            || stream.has_pending_work()
            || stream.holds_fine_regions()
        {
            return;
        }
        hover.requested = true;
        let centres: Vec<_> = symmetry
            .reflections()
            .map(|mask| symmetry.reflect_point(point, mask))
            .collect();
        let start = self.perf.as_ref().map(Perf::now);
        let regions = stream.pre_refine_brush(&centres, radius);
        if regions > 0 {
            self.camera_work_pending = true;
        }
        if let (Some(perf), Some(start)) = (&self.perf, start) {
            perf.span(
                "grab-hover",
                start,
                perf.now(),
                &[("regions", regions as f64)],
            );
        }
    }

    fn advance_stream(&mut self, between_frames: Option<Duration>) {
        // The current gesture's pose is expressed in the published atlas.
        // Do not change that basis on a simultaneous camera movement.
        if self.project.drag.is_some() && self.project.pending_base.is_some() {
            return;
        }
        if between_frames.is_some()
            && self.is_sculpt()
            && (self.live_volume_preview() || !self.gpu.can_present())
        {
            return;
        }
        let refining = self.refining_sculpt() && between_frames.is_none();
        let sculpt_edits = if self.is_sculpt() {
            self.total_edits()
        } else {
            0
        };
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        if self.streaming && self.scene.is_sculpt() {
            let minimum = if self.lod_hold {
                Some(1)
            } else if self.adaptive_sculpt_edits {
                Some(preview_pacing::sculpt_edit_min_cells(sculpt_edits))
            } else {
                self.sculpt_edit_min_cells
            };
            renderer.set_progressive_edit_min_cells(minimum);
        }
        let started = Instant::now();
        if let (Some(worker), Some(stream)) = (&mut self.edit_worker, renderer.stream_mut()) {
            worker.poll(stream, self.perf.as_ref(), sculpt_edits);
            if self.project.pending_base.is_some() {
                // A single generated operand can contain hundreds of cutters,
                // regardless of the number of authored brush strokes.
                stream.set_edit_offload_min_cells(1);
            }
        }
        let eye = self.camera.eye();
        let forward = self.camera.forward();
        let fov = self.camera.fov_y;
        let perf_start = self.perf.as_ref().map(Perf::now);
        let callback_start = if between_frames.is_some() {
            started
        } else {
            self.last
        };
        let refill_ms = self
            .refinement_pacing
            .plan_budget_ms(callback_start.elapsed().as_secs_f64() * 1000.0);
        if self.scene.is_sculpt() && between_frames.is_none() {
            let camera_ms = self
                .perf
                .as_ref()
                .and_then(|perf| perf.camera_plan_ms)
                .unwrap_or(if refining { refill_ms } else { CAMERA_PLAN_MS });
            renderer.set_camera_work_budget(Some(camera_ms));
        }
        let plan_ms = self
            .perf
            .as_ref()
            .and_then(|perf| perf.edit_plan_ms)
            .or_else(|| {
                // The released pose remains visible. Amortize the GPU cost of
                // a dispatch across more bricks while the camera is idle.
                if self.project.pending_base.is_some() && self.project.drag.is_none() {
                    return Some(refill_ms);
                }
                // Accelerate only the captured gesture's own final revision.
                let committing = self.sculpt_volume.as_ref().and_then(|v| v.commit_revision);
                if refining && committing.is_some() {
                    let stream = renderer.stream()?;
                    let next = stream
                        .pending_revision()
                        .or_else(|| stream.next_queued_revision());
                    if next.map(|r| r.number) == committing {
                        return Some(refill_ms);
                    }
                }
                // A short pick leaves time to finish a dab before submitting
                // this frame. Keep the ordinary budget for background refill.
                if let Some(dabs) = &self.sculpt_dabs {
                    let stream = renderer.stream()?;
                    if between_frames.is_none()
                        && (stream.pending_revision().is_some() || stream.queued_revisions() > 0)
                    {
                        return Some(
                            dabs.pacing
                                .plan_budget_ms(callback_start.elapsed().as_secs_f64() * 1000.0),
                        );
                    }
                }
                self.sculpt_deformation
                    .as_ref()?
                    .preview_budget_ms(renderer, callback_start)
            })
            .unwrap_or(EDIT_PLAN_MS);
        renderer.set_stream_plan_budget_ms(plan_ms);
        let (budget, result) = if let Some(cap) = between_frames {
            let budget = self
                .stream_budget
                .unwrap_or(DEFAULT_STREAM_BUDGET)
                .min(DEFAULT_STREAM_BUDGET);
            (
                budget,
                renderer.stream_step_between_frames(
                    eye,
                    forward,
                    fov,
                    budget,
                    cap.saturating_sub(started.elapsed()),
                ),
            )
        } else {
            // Idle refills may visit more cells, still bounded by the
            // callback deadline. Keep the smaller cap during navigation.
            let budget = self.stream_budget.unwrap_or(if refining {
                4 * DEFAULT_STREAM_BUDGET
            } else {
                DEFAULT_STREAM_BUDGET
            });
            (
                budget,
                renderer.stream_step_interactive(eye, forward, fov, budget),
            )
        };
        // The retained preview already covers the edited region.
        // Re-tracing it on every staging slice and partial publication can
        // starve the very bakes it is hiding. Camera and revision are part
        // of the trace key. Always redraw at retirement, failure or a move
        // of the underlying clipmap, even with a stationary camera.
        let retained = renderer.retained_model_preview();
        let hidden = retained
            || self
                .project
                .pending_base
                .as_ref()
                .is_some_and(|p| p.accepted.is_some());
        if !hidden
            || result.as_ref().map_or(true, |s| {
                s.failed.is_some()
                    || s.published
                        .as_ref()
                        .is_some_and(|p| !retained || p.regions.is_none())
            })
        {
            self.sculpt_trace = None;
        }
        if between_frames.is_none() {
            self.camera_work_pending = result.as_ref().is_ok_and(|step| step.camera_pending);
            if let Ok(step) = &result {
                if let Some(stream) = renderer.stream_mut().filter(|_| step.failed.is_none()) {
                    if step.active_edit_revision.is_none()
                        && step.published.is_some()
                        && step.queued_revisions > 0
                    {
                        let start = self.perf.as_ref().map(Perf::now);
                        let admitted = stream.admit_queued_edit_on_published_stack();
                        if let (Some(perf), Some(start), Some(revision)) =
                            (&self.perf, start, admitted)
                        {
                            perf.span(
                                "edit-admit",
                                start,
                                perf.now(),
                                &[("revision", revision as f64)],
                            );
                        }
                    }
                    if let Some(worker) = &mut self.edit_worker {
                        worker.submit(stream, self.perf.as_ref());
                    }
                }
            }
            self.stream_ms = started.elapsed().as_secs_f64() * 1000.0;
        }
        if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
            perf.stream_step(
                start,
                self.frame_count + 1,
                budget,
                renderer,
                &result,
                between_frames.is_some(),
            );
        }
        if let Some(fence) = self
            .stream_fence
            .as_ref()
            .filter(|_| between_frames.is_some())
        {
            if result.as_ref().map_or(true, |step| {
                step.baked > 0 || step.classifier_submitted.is_some()
            }) {
                fence.mark(&self.gpu);
            }
        }
        if let Err(error) = result {
            self.status = format!("stream: {error}");
        }
    }

    fn navigating(&self) -> bool {
        self.navigation_until.is_some_and(|until| self.last < until)
    }

    fn allow_background_stream(&self) -> bool {
        // A retained analytic release leaves room for one fenced work
        // slice before the next frame. Sampled releases need that time
        // for progressive grid capture instead.
        !self.navigating()
            && (self.project.pending_base.is_none()
                || self
                    .renderer
                    .as_ref()
                    .is_some_and(|r| r.selection_active() || r.model_patch_bounds().is_some()))
    }

    fn can_schedule_background_stream(&self) -> bool {
        self.stream_fence.is_some()
            && self.allow_background_stream()
            && !self.live_volume_preview()
            && self.streaming
            && self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::stream)
                .is_some_and(|stream| {
                    stream.has_pending_update()
                        && stream.pending_bricks() > 0
                        && !stream.waiting_for_edit_plan()
                })
    }

    fn run_background_stream(&mut self, next_frame_at: Instant) {
        // Worker replies can arrive independently of the scheduled callback.
        if !self.allow_background_stream() {
            return;
        }
        let Some(fence) = &self.stream_fence else {
            return;
        };
        let now = Instant::now();
        let slack = next_frame_at
            .saturating_duration_since(now)
            .saturating_sub(FRAME_RESERVE);
        let busy = !fence.ready();
        let too_late = slack < Duration::from_millis(1);
        let perf_start = self.perf.as_ref().map(Perf::now);
        if !busy && !too_late {
            self.advance_stream(Some(slack.min(BACKGROUND_PLAN_CAP)));
            self.sync_edit_failure();
        }
        if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
            let kind = if busy || too_late {
                "background-skip"
            } else {
                "background-task"
            };
            perf.span(
                kind,
                start,
                perf.now(),
                &[("gpuBusy", f64::from(busy)), ("late", f64::from(too_late))],
            );
        }
    }

    fn present_scene(&mut self, frame_started: Instant, output: ViewOutput) -> bool {
        // A held part brush can reuse its last image. Changes to the brush
        // invalidate sculpt_trace before presentation. Use the spare frames
        // for the next local surface without competing with new samples.
        let held_part = self.project.local.stroke.is_some() && self.sculpt_trace.is_some();
        if !self.navigating()
            && (!self.live_volume_preview() || held_part)
            && self.gpu.can_present()
            && self.stream_fence.as_ref().is_none_or(StreamFence::ready)
        {
            let start = self.perf.as_ref().map(Perf::now);
            // Refinement of a disposable release grid can otherwise restart
            // on every stroke and starve the reusable part atlas indefinitely.
            if let Some((total, bytes, ready)) = self
                .renderer
                .as_mut()
                .and_then(ClipmapRenderer::bake_part_bricks)
            {
                let upgraded = ready
                    && self
                        .renderer
                        .as_mut()
                        .is_some_and(ClipmapRenderer::upgrade_part_preview);
                if upgraded {
                    self.sculpt_trace = None;
                }
                if let Some(fence) = &self.stream_fence {
                    fence.mark(&self.gpu);
                }
                if ready {
                    if let (Some(perf), Some(start)) = (&self.perf, start) {
                        perf.span(
                            "part-cache",
                            start,
                            perf.now(),
                            &[
                                ("bricks", f64::from(total)),
                                ("bytes", bytes as f64),
                                ("upgraded", f64::from(upgraded)),
                            ],
                        );
                    }
                }
            } else if let Some((edits, bricks, bytes, ready)) = self
                .renderer
                .as_mut()
                .and_then(ClipmapRenderer::bake_part_surface)
            {
                let upgraded = ready
                    && self
                        .renderer
                        .as_mut()
                        .is_some_and(ClipmapRenderer::upgrade_part_preview);
                if upgraded {
                    self.sculpt_trace = None;
                }
                if let Some(fence) = &self.stream_fence {
                    fence.mark(&self.gpu);
                }
                if let (Some(perf), Some(start)) = (&self.perf, start) {
                    perf.span(
                        "part-surface",
                        start,
                        perf.now(),
                        &[
                            ("edits", f64::from(edits)),
                            ("bricks", f64::from(bricks)),
                            ("bytes", bytes as f64),
                            ("upgraded", f64::from(upgraded)),
                            ("ready", f64::from(ready)),
                        ],
                    );
                }
            } else if let Some(ready) = self
                .renderer
                .as_mut()
                .and_then(ClipmapRenderer::advance_model_preview)
            {
                if ready {
                    self.sculpt_trace = None;
                }
                if let Some(fence) = &self.stream_fence {
                    fence.mark(&self.gpu);
                }
                if let (Some(perf), Some(start)) = (&self.perf, start) {
                    perf.span(
                        "model-refine",
                        start,
                        perf.now(),
                        &[("ready", f64::from(ready))],
                    );
                }
            }
        }
        if self.project.model_mode
            && (!self.navigating() || self.project.drag.is_some())
            && self.gpu.can_present()
            && self.stream_fence.as_ref().is_none_or(StreamFence::ready)
        {
            let start = self.perf.as_ref().map(Perf::now);
            if let Some((batch, total, bytes, ready, reused)) = self
                .renderer
                .as_mut()
                .and_then(ClipmapRenderer::bake_selection)
            {
                if ready {
                    if let Some(drag) = &mut self.project.drag {
                        if let Some((projects::ModelSample::Pose(id, poses), stamp)) =
                            drag.when_ready.take()
                        {
                            if self
                                .renderer
                                .as_ref()
                                .is_some_and(|r| r.selection_covers(&id, &poses))
                            {
                                drag.pending =
                                    Some((projects::ModelSample::Pose(id, poses), stamp));
                            }
                        }
                    }
                }
                if let Some(fence) = &self.stream_fence {
                    fence.mark(&self.gpu);
                }
                if let (Some(perf), Some(start)) = (&self.perf, start) {
                    perf.span(
                        "selection-bake",
                        start,
                        perf.now(),
                        &[
                            ("bricks", f64::from(batch)),
                            ("reused", f64::from(reused)),
                            ("total", f64::from(total)),
                            ("bytes", bytes as f64),
                            ("ready", f64::from(ready)),
                        ],
                    );
                }
            }
        }
        self.retire_sculpt_volume();
        if self
            .project
            .drag
            .as_ref()
            .is_some_and(|d| d.pending.is_some())
        {
            let ready = self.gpu.can_present();
            self.project.resolution.observe(self.interval_ms, ready);
            if ready {
                self.render_model_drag();
            }
        }
        if self.gpu.can_present() {
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.submit_dab_preview();
            }
        }
        let Some(renderer) = self.renderer.as_ref() else {
            return true;
        };
        if renderer.gpu_timers_enabled() {
            if let Some(perf) = self.perf.as_ref() {
                perf.gpu_spans(renderer);
            }
        }
        let ready = self.gpu.can_present();
        let (width, height) = output.size;
        let target = if self
            .turn_quality_until
            .is_some_and(|until| frame_started < until)
        {
            height.min(TURN_TRACE_HEIGHT)
        } else {
            height
        };
        // A released preview or a partially refined view can still be
        // expensive to trace. Scale only the moving image, never the bricks.
        let moving_pose = self
            .project
            .drag
            .as_ref()
            .and_then(|d| d.moving_until)
            .is_some_and(|until| frame_started < until);
        let moving_brush = self
            .sculpt_dabs
            .as_ref()
            .and_then(|d| d.moving_until)
            .or_else(|| self.project.local.stroke.as_ref()?.moving_until)
            .is_some_and(|until| frame_started < until);
        let moving_view =
            self.turn_quality_enabled && (self.navigating() || moving_pose || moving_brush);
        let trace_height =
            self.navigation_resolution
                .height(target, moving_view, ready, self.interval_ms);
        if !ready {
            if let Some(perf) = self.perf.as_ref() {
                let now = perf.now();
                perf.span("frame-backpressure", now, now, &[]);
            }
            return true;
        }
        self.gpu.resize_to_canvas(self.canvas);
        let trace_size = if trace_height < height {
            ((width * trace_height / height).max(1), trace_height)
        } else {
            (width, height)
        };
        let settings = RenderSettings {
            width: renderer.width() as usize,
            height: renderer.height() as usize,
            max_steps: 256,
            epsilon: 1e-3,
            max_distance: 2100.0,
        };
        let camera = self.camera.to_camera();
        let started = Instant::now();
        let perf_start = self.perf.as_ref().map(Perf::now);
        let shot_spheres = (!self.shooter.is_empty()).then(|| self.shooter.spheres());
        let actors = if shot_spheres.is_some() {
            None
        } else {
            self.actors
                .as_ref()
                .map(|demo| demo.sample(camera, started))
        };
        let pipe = self
            .scene_field
            .as_ref()
            .filter(|_| self.edit_tool == EditTool::CutPipe)
            .map(|scene| {
                (
                    scene,
                    CutPipe::from_camera_with_up(&camera, self.player.is_some(), self.camera.up()),
                )
            });
        let volume_render_supported = shot_spheres.is_none()
            && actors.as_ref().is_none_or(|a| a.spheres().is_empty())
            && pipe.is_none();
        // Hover only changes the DOM overlay. Keep presenting the last full
        // texture without dispatching another ray per pixel for the same view.
        // Dynamic and diagnostic passes also overwrite that texture.
        let next_trace = (self.is_sculpt()
            && self.debug == DebugView::Shaded
            && shot_spheres.is_none()
            && actors.is_none()
            && pipe.is_none()
            && (self.project.drag.is_some()
                || self.live_dab_stroke()
                || self.project.local.stroke.is_some()
                || self.pending_local().is_some()
                || renderer.retained_model_preview()
                || !renderer.sculpt_volume_active()))
        .then(|| SculptTrace {
            camera,
            aspect: output.aspect,
            extent: trace_size,
            revision: renderer.revision_number(),
            shadows: self.shadows,
        });
        let reuse = next_trace.is_some() && self.sculpt_trace == next_trace;
        let result = if reuse {
            Ok(())
        } else if let Some(spheres) = shot_spheres {
            renderer.render_presentation_with_actors(
                &camera, &settings, self.debug, trace_size, spheres, pipe,
            )
        } else if let Some(actors) = &actors {
            renderer.render_presentation_with_actors(
                &camera,
                &settings,
                self.debug,
                trace_size,
                actors.spheres(),
                pipe,
            )
        } else if let Some((scene, pipe)) = pipe {
            renderer.render_presentation_with_cut_pipe(
                &camera, &settings, self.debug, trace_size, scene, pipe,
            )
        } else {
            renderer.render_for_presentation_extent(&camera, &settings, self.debug, trace_size)
        };
        self.render_ms = started.elapsed().as_secs_f64() * 1000.0;
        if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
            perf.span(
                if reuse {
                    "render-reuse"
                } else {
                    "render-submit"
                },
                start,
                perf.now(),
                &[
                    ("frame", (self.frame_count + 1) as f64),
                    ("traceWidth", f64::from(trace_size.0)),
                    ("traceHeight", f64::from(trace_size.1)),
                    ("activePose", f64::from(renderer.selection_active())),
                    ("surfaceEdits", f64::from(renderer.part_surface_edits())),
                    (
                        "analyticPatch",
                        f64::from(renderer.model_patch_bounds().is_some()),
                    ),
                    ("liveDabs", renderer.dab_preview_count() as f64),
                    (
                        "basePending",
                        f64::from(self.project.pending_base.is_some()),
                    ),
                    (
                        "refining",
                        f64::from(
                            renderer
                                .stream()
                                .is_some_and(|s| s.has_unresolved_regions_excluding_held()),
                        ),
                    ),
                    ("revision", renderer.revision_number() as f64),
                    ("navigating", f64::from(self.navigating())),
                ],
            );
        }
        self.sculpt_trace = if result.is_ok() { next_trace } else { None };
        if let Err(error) = result {
            if self.frame_count == 0 {
                self.fail(&format!("render: {error}"));
                return false;
            }
            self.status = format!("render: {error}");
        } else {
            let source = (renderer.width(), renderer.height());
            let present_started = Instant::now();
            let perf_start = self.perf.as_ref().map(Perf::now);
            if let Err(error) = self.gpu.present(source, trace_size, output.fill_viewport) {
                self.fail(&error);
                return false;
            }
            if let Some(callback) = self.project.thumbnail.take() {
                let _ = callback.call1(&JsValue::NULL, self.canvas.as_ref());
            }
            self.last_camera = camera;
            self.last_output = output;
            if let Some(last) = self.last_present.replace(frame_started) {
                let interval_ms =
                    frame_started.saturating_duration_since(last).as_secs_f64() * 1000.0;
                self.frame_ms = self.frame_ms * 0.9 + interval_ms * 0.1;
            }
            self.present_ms = present_started.elapsed().as_secs_f64() * 1000.0;
            if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
                let end = perf.now();
                let frame = self.frame_count + 1;
                perf.span(
                    "present-submit",
                    start,
                    end,
                    &[
                        ("frame", frame as f64),
                        ("revision", renderer.revision_number() as f64),
                        (
                            "deformationRefill",
                            f64::from(
                                renderer
                                    .stream()
                                    .is_some_and(|s| s.deformation_refill_pending()),
                            ),
                        ),
                        (
                            "previewId",
                            self.sculpt_volume.as_ref().map_or(0.0, |preview| {
                                if preview.displayed_warp.is_none()
                                    || (volume_render_supported && renderer.sculpt_volume_active())
                                {
                                    preview.update_id as f64
                                } else {
                                    0.0
                                }
                            }),
                        ),
                    ],
                );
                for input in self.dab_inputs.drain(..) {
                    perf.span(
                        "dab-to-submit",
                        input,
                        end,
                        &[
                            ("frame", frame as f64),
                            ("liveDabs", renderer.dab_preview_count() as f64),
                        ],
                    );
                }
                perf.camera_coverage(end, frame, &camera, output.aspect, renderer);
                if let Some(actors) = &actors {
                    perf.span(
                        "actor-submit",
                        start,
                        end,
                        &[
                            ("frame", frame as f64),
                            ("sequence", actors.sequence as f64),
                            ("ageMs", actors.age_ms(Instant::now())),
                            ("actors", actors.spheres().len() as f64),
                            ("revision", renderer.revision_number() as f64),
                            (
                                "atlasInUse",
                                renderer.stream().map_or(0, |stream| stream.atlas_in_use()) as f64,
                            ),
                        ],
                    );
                }
            }
            if let (Some(demo), Some(actors)) = (&mut self.actors, actors) {
                demo.note_presented(actors);
            }
            self.frame_count += 1;
            if self.frame_count == 1 {
                // The sculpt workspace starts by itself; other scenes wait
                // for the Start click that captures the pointer.
                if !self.started {
                    self.hud.show_start("");
                }
                set_global("__sdfReady", &JsValue::TRUE);
            }
            if self.frame_count == 1 || self.frame_count % 10 == 0 {
                set_global("__sdfFrames", &JsValue::from_f64(self.frame_count as f64));
            }
        }

        let work_ms = frame_started.elapsed().as_secs_f64() * 1000.0;
        self.max_frame_ms = self.max_frame_ms.max(work_ms);
        if work_ms > 100.0 {
            log::warn!(
                "slow frame: {work_ms:.0} ms (stream {:.0}, render {:.0}, present {:.0}, queue {:.0}, interval {:.0})",
                self.stream_ms,
                self.render_ms,
                self.present_ms,
                self.queue_ms,
                self.interval_ms
            );
        }
        if frame_started.duration_since(self.last_hud).as_secs_f64() > 0.2 {
            self.last_hud = frame_started;
            self.update_hud();
        }
        true
    }

    fn edit_count(&self) -> usize {
        self.session.as_ref().map_or(0, |session| session.len()) + self.pending_stamps.len()
    }

    fn total_edits(&self) -> usize {
        self.baked_edits + self.edit_count()
    }

    fn refresh_cursor(&self) {
        let sculpt = self.is_sculpt();
        let cursor = if self.pointer_locked || sculpt {
            // The sculpt ring replaces the system cursor over the canvas.
            "none"
        } else if matches!(self.edit_tool, EditTool::Off | EditTool::CutPipe) {
            "grab"
        } else {
            "crosshair"
        };
        let _ = self.canvas.style().set_property("cursor", cursor);
        let _ = self
            .canvas
            .toggle_attribute_with_force("data-cut-pipe", self.edit_tool == EditTool::CutPipe);
        let _ = self
            .canvas
            .toggle_attribute_with_force("data-sculpt-mode", sculpt);
        self.refresh_pointer_hint();
    }

    fn refresh_pointer_hint(&self) {
        let locked = web_sys::window()
            .and_then(|window| window.document())
            .and_then(|document| document.pointer_lock_element())
            .is_some();
        self.hud.pointer_free.set_hidden(locked);
        self.hud.pointer_captured.set_hidden(!locked);
    }

    fn refresh_smooth_toggle(&self) {
        self.hud
            .smooth_toggle
            .set_inner_text(self.edit_tool.smooth_toggle_target().label());
    }

    fn fire_shot(&mut self, cursor: Option<(f64, f64)>) {
        let (x, y) = cursor.unwrap_or_else(|| {
            (
                self.canvas.client_width() as f64 * 0.5,
                self.canvas.client_height() as f64 * 0.5,
            )
        });
        let ray = self.pick_ray(x, y).or_else(|| {
            self.pick_ray(
                self.canvas.client_width() as f64 * 0.5,
                self.canvas.client_height() as f64 * 0.5,
            )
        });
        let Some(ray) = ray else {
            self.status = "shoot: the view is not visible".into();
            return;
        };
        let scene = self
            .renderer
            .as_ref()
            .and_then(ClipmapRenderer::published_revision)
            .map(|revision| &revision.scene)
            .or(self.scene_field.as_ref());
        let Some(scene) = scene else {
            self.status = "shoot: the scene is still loading".into();
            return;
        };
        if self.shooter.fire(&ray, scene) {
            self.status = format!("shot fired · {} balls", self.shooter.len());
        } else {
            self.status = "shoot: no room for the muzzle".into();
        }
    }

    fn set_edit_tool(&mut self, tool: EditTool) {
        if tool.is_deformation() && !self.is_sculpt() {
            return;
        }
        if !matches!(tool, EditTool::Off | EditTool::CutPipe) {
            if self.session.is_none() {
                self.status = "live editing needs a streaming clipmap".into();
                return;
            }
            self.last_edit_tool = tool;
        }
        if tool == EditTool::CutPipe && self.edit_tool != EditTool::CutPipe {
            self.tool_before_cut_pipe = self.edit_tool;
        }
        if tool != self.edit_tool {
            self.next_spray = None;
            if let Some(active) = self
                .sculpt_deformation
                .as_mut()
                .filter(|a| a.volume_preview)
            {
                active.released = true;
                self.input.borrow_mut().cancel_pointer();
            }
        }
        self.edit_tool = tool;
        self.prepare_symmetry_preview();
        self.input.borrow_mut().set_brush_enabled(
            !self.project.model_mode && !matches!(tool, EditTool::Off | EditTool::CutPipe),
        );
        self.status = if tool == EditTool::CutPipe {
            "cut pipe active · K turns it off".into()
        } else {
            format!("edit: {}", tool.label())
        };
        self.refresh_cursor();
        self.refresh_smooth_toggle();
        self.hud.sync_brush_operation(tool);
        self.hud.sync_sculpt_brush(tool);
        self.sync_material_ui();
    }

    fn set_brush_preset(&mut self, preset: u8) {
        if !(1..=9).contains(&preset) {
            return;
        }
        self.brush = if self.is_sculpt() {
            SCULPT_BRUSH_PRESETS[preset as usize - 1]
        } else {
            BRUSH_PRESETS[preset as usize - 1]
        };
        self.status = format!("brush radius {:.2} m", self.brush_radius());
    }

    fn step_brush(&mut self, grow: bool) {
        let step = if self.brush < 0.5 {
            0.05
        } else if self.brush < 2.0 {
            0.1
        } else {
            0.25
        };
        let next = if grow {
            self.brush + step
        } else {
            self.brush - step
        };
        // Keep the value on the slider's 0.05 m grid.
        let maximum = if self.is_sculpt() { 0.8 } else { 8.0 };
        self.brush = (next.clamp(0.05, maximum) * 20.0).round() / 20.0;
        self.status = format!("brush radius {:.2} m", self.brush_radius());
    }

    fn toggle_edit(&mut self) {
        let next = if self.edit_tool == EditTool::Off {
            self.last_edit_tool
        } else {
            EditTool::Off
        };
        self.set_edit_tool(next);
    }

    fn set_fine_region_hold(&mut self, hold: bool) {
        self.deformation_hold = hold;
        if let Some(stream) = self.renderer.as_mut().and_then(ClipmapRenderer::stream_mut) {
            stream.set_hold_fine_regions(hold || self.lod_hold);
        }
    }

    fn clear_sculpt_volume(&mut self) {
        if self.sculpt_volume.take().is_some() {
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.clear_sculpt_volume();
            }
        }
    }

    /// Coarse publication is enough to pick from the new scene, but showing
    /// it inside the brush would lose detail until the fine bricks arrive.
    fn retire_sculpt_volume(&mut self) {
        let Some(commit) = self.sculpt_volume.as_ref().and_then(|p| p.commit_revision) else {
            return;
        };
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        let published = renderer.revision_number();
        if published > commit
            || (published == commit
                && !renderer
                    .stream()
                    .is_some_and(|s| s.deformation_refill_pending()))
        {
            self.clear_sculpt_volume();
        }
    }

    fn update_sculpt_volume_warp(&mut self, warp: Option<Warp>, timestamp: Option<f64>) -> bool {
        let preview = self
            .sculpt_volume
            .as_mut()
            .expect("the volume was captured");
        if warp == preview.displayed_warp {
            return true;
        }
        let started = self.perf.as_ref().map(Perf::now);
        let renderer = self
            .renderer
            .as_mut()
            .expect("the volume renderer was checked");
        renderer.set_sculpt_volume_warp(warp);
        let accepted = warp.is_none() || renderer.sculpt_volume_active();
        self.sculpt_volume_sequence += 1;
        if accepted {
            preview.displayed_warp = warp;
            preview.update_id = self.sculpt_volume_sequence;
        }
        if let (Some(perf), Some(start)) = (&self.perf, started) {
            perf.span(
                "sculpt-volume-preview",
                start,
                perf.now(),
                &[
                    ("previewId", self.sculpt_volume_sequence as f64),
                    ("inputStart", timestamp.unwrap_or(-1.0)),
                    ("warped", f64::from(warp.is_some())),
                    ("accepted", f64::from(accepted)),
                ],
            );
        }
        accepted
    }

    fn has_active_deformation(&self) -> bool {
        self.sculpt_deformation.as_ref().is_some_and(|active| {
            active.last_warp.is_some()
                || (active.volume_preview
                    && self
                        .sculpt_volume
                        .as_ref()
                        .is_some_and(|p| p.displayed_warp.is_some()))
        })
    }

    /// Record each freshly queued sculpt dab as its own undo step and clear
    /// the redo stack, as a new edit does in the world viewer.
    fn record_sculpt_dabs(&mut self, handles: &[EditHandle]) {
        if handles.is_empty() {
            return;
        }
        self.project.model_edited();
        self.sculpt_redo.clear();
        for &handle in handles {
            self.sculpt_strokes.push(SculptStroke::Dab { handle });
        }
    }

    fn live_dab_stroke(&self) -> bool {
        self.sculpt_dabs.as_ref().is_some_and(|s| s.batch.is_some())
    }

    fn flush_dab_batch(&mut self) {
        let Some(stamps) = self.sculpt_dabs.as_mut().and_then(|s| s.batch.take()) else {
            return;
        };
        if !stamps.is_empty() && self.queue_stamps(&stamps, true).is_none() {
            if let Some(renderer) = &mut self.renderer {
                renderer.clear_sculpt_volume();
            }
            self.status = "Brush stroke could not be published".into();
        }
        self.sculpt_trace = None;
    }

    fn finish_sculpt_stroke(&mut self) {
        self.flush_dab_batch();
        if let Some(active) = self.sculpt_deformation.take() {
            if active.volume_preview
                && self
                    .sculpt_volume
                    .as_ref()
                    .is_some_and(|p| p.commit_revision.is_none())
            {
                self.clear_sculpt_volume();
            }
            if active.last_warp.is_some() {
                self.project.model_edited();
                self.sculpt_redo.clear();
                self.sculpt_strokes
                    .push(SculptStroke::Deformation(active.stroke));
            }
        }
        self.next_spray = None;
        self.sculpt_last_stamp = None;
        self.sculpt_dabs = None;
        self.set_fine_region_hold(false);
    }

    fn can_queue_sculpt_edit(&self) -> bool {
        self.project.pending_base.is_none()
            && self.session.is_some()
            && self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::stream)
                .is_some_and(|stream| stream.can_queue_revision())
    }

    /// Start an additive/subtractive sculpt gesture with a sphere dab. A press
    /// that misses the clay never starts a stroke, so the gesture remains an
    /// orbit drag. Each dab is an independent edit and undo step, as in the
    /// world brush.
    fn start_sculpt_dab(
        &mut self,
        x: f64,
        y: f64,
        timestamp: Option<f64>,
        invert: bool,
        now: Instant,
    ) -> bool {
        if !self.can_queue_sculpt_edit() {
            self.status = "edit rejected: the stream queue is full".into();
            return false;
        }
        if !self.begin_pick(x, y, timestamp, invert) {
            return false;
        }
        self.sculpt_last_stamp = Some((x, y));
        self.next_spray = Some(now + SPRAY_INTERVAL);
        true
    }

    /// Place another dab while the pointer is held and has moved at least the
    /// brush spacing. Timing and queue-readiness guards match the world brush,
    /// so a drag cannot bank revisions behind a slower stream.
    fn sample_sculpt_dab(&mut self, frame: &input::FrameInput, now: Instant) {
        if self.live_dab_stroke()
            || frame.fast
            || self.sculpt_deformation.is_some()
            || self.edit_tool.is_deformation()
            || !self.sculpt_stroke
            || !self.sculpt_history_actions.is_empty()
        {
            return;
        }
        let Some((x, y)) = frame.brush_held else {
            return;
        };
        if self.next_spray.is_none_or(|next| now < next) {
            return;
        }
        let spacing = (self.sculpt_radius_px * SCULPT_DAB_SPACING_FRACTION).max(2.0);
        if self
            .sculpt_last_stamp
            .is_some_and(|(last_x, last_y)| (x - last_x).hypot(y - last_y) < spacing)
        {
            return;
        }
        let Some(stream) = self.renderer.as_ref().and_then(ClipmapRenderer::stream) else {
            return;
        };
        let queued_revisions = stream.queued_revisions();
        let queue_empty = queued_revisions == 0;
        let edit_in_flight = stream.pending_revision().is_some();
        let can_stamp = queue_empty && (!self.wait_for_stroke_edit || !edit_in_flight);
        if !can_stamp {
            if let Some(perf) = &self.perf {
                let at = perf.now();
                perf.span(
                    "stroke-backpressure",
                    at,
                    at,
                    &[
                        ("activeEdit", f64::from(edit_in_flight)),
                        ("queuedRevisions", queued_revisions as f64),
                    ],
                );
            }
            return;
        }
        self.next_spray = Some(now + SPRAY_INTERVAL);
        if self.begin_pick(x, y, None, frame.invert) {
            self.sculpt_last_stamp = Some((x, y));
        }
    }

    fn sculpt_capture_ready(&self) -> bool {
        self.sculpt_volume
            .as_ref()
            .is_none_or(|p| p.commit_revision.is_some())
            && self.session.as_ref().is_some_and(|session| {
                self.renderer
                    .as_ref()
                    .and_then(ClipmapRenderer::stream)
                    .is_some_and(|stream| {
                        stream.queued_revisions() == 0
                            && stream
                                .published_revision()
                                .is_some_and(|published| published.number == session.number())
                            && stream
                                .pending_revision()
                                .is_none_or(|pending| pending.number == session.number())
                    })
            })
    }

    /// Capture the picked surface and screen-facing plane at pointer press.
    fn start_deformation(&mut self, tool: EditTool, press: input::BrushPress) -> bool {
        let Some(session) = self.session.as_ref() else {
            return false;
        };
        let (x, y) = press.position;
        let view = self.sculpt_view();
        let Some(ray) = self.pick_ray_for(&view, x, y) else {
            return false;
        };
        let Some(revision) = self
            .renderer
            .as_ref()
            .and_then(ClipmapRenderer::stream)
            .and_then(|stream| {
                stream
                    .last_queued_revision()
                    .or_else(|| stream.pending_revision())
                    .or_else(|| stream.published_revision())
            })
        else {
            return false;
        };
        let Some((_, centre)) = self.sculpt_picker.trace(revision, ray) else {
            return false;
        };
        let normal = dab::surface_normal(&revision.scene, centre);
        let forward = (view.camera.target - view.camera.eye).normalize_or_zero();
        let right = forward.cross(view.camera.up).normalize_or_zero();
        let up = right.cross(forward);
        let before = session
            .deformation()
            .with_lattice_scale(self.lattice_scale());
        let number = revision.number;
        let stable = session.number() == number && self.sculpt_capture_ready();
        let radius = self.brush_radius();
        let radius_px = self.brush_radius_px(centre).max(0.5);
        let symmetry = self.symmetry.active();
        let volume_preview = if self.sculpt_volume_enabled {
            let started = self.perf.as_ref().map(Perf::now);
            // grab_drag caps translation in the press plane and widens the
            // support in proportion to travel. Pinch and Expand stay put.
            let travel = if tool == EditTool::Grab {
                radius * self.deformation_strength
            } else {
                0.0
            };
            let support = radius.max(travel / MAX_GRAB_FRACTION);
            // A new gesture may reuse the atlas as soon as its source is
            // published, even if the previous Grab is still masking L0 holes.
            if stable {
                self.clear_sculpt_volume();
            }
            let accepted = stable
                && self.actors.is_none()
                && self.shooter.is_empty()
                && self.renderer.as_mut().is_some_and(|renderer| {
                    renderer
                        .begin_symmetric_sculpt_volume(centre, forward, travel, support, symmetry)
                });
            if accepted {
                self.sculpt_volume = Some(SculptVolumePreview::default());
            }
            if let (Some(perf), Some(start)) = (&self.perf, started) {
                perf.span(
                    "sculpt-volume-begin",
                    start,
                    perf.now(),
                    &[
                        ("revision", number as f64),
                        ("accepted", f64::from(accepted)),
                        ("stable", f64::from(stable)),
                        ("captureRegions", symmetry.reflections().count() as f64),
                        (
                            "persistentBytes",
                            self.renderer
                                .as_ref()
                                .map_or(0.0, |renderer| renderer.stats().persistent_bytes as f64),
                        ),
                        ("inputStart", press.timestamp),
                    ],
                );
            }
            accepted
        } else {
            false
        };
        self.sculpt_deformation = Some(ActiveDeformation {
            tool,
            symmetry,
            centre,
            normal: if normal.length() > 0.0 {
                normal
            } else {
                -ray.dir
            },
            radius,
            radius_px,
            strength: self.deformation_strength,
            right,
            up,
            press: (x, y),
            target: (x, y),
            target_timestamp: Some(press.timestamp),
            released: false,
            volume_preview,
            last_warp: None,
            last_preview: None,
            pacing: PreviewPacing::default(),
            stroke: DeformationStroke {
                after: before.clone(),
                before,
            },
        });
        self.status = if symmetry.enabled() && self.sculpt_volume_enabled && !volume_preview {
            format!(
                "{} · GPU capture unavailable · r {:.2} m",
                tool.label(),
                self.brush_radius()
            )
        } else {
            format!("{} · r {:.2} m", tool.label(), self.brush_radius())
        };
        self.set_fine_region_hold(!volume_preview && self.hold_l0_until_release);
        true
    }

    /// Advance the active drag towards its latest target. By default pointer
    /// samples are dropped while a preview revision is still in flight; outside
    /// a fine-region hold, unresolved published fine regions also delay the
    /// next preview, so only the latest target is queued when the renderer is
    /// ready. During a hold, only unresolved regions above L0 impose
    /// `deform_preview_interval` between previews. A release always
    /// bypasses the throttle and is retried until the final position can be
    /// queued. With `perf_deform_preview_throttle=0` the older
    /// one-queued-preview behavior is restored.
    fn preview_deformation(&mut self) -> bool {
        let Some(active) = self.sculpt_deformation.as_ref() else {
            return false;
        };
        let warp = active.warp();
        let commit = active.released;
        let volume_preview = active.volume_preview;
        let timestamp = active.target_timestamp;
        if volume_preview && !commit {
            let preview = self
                .sculpt_volume
                .as_ref()
                .expect("the volume was captured");
            if warp != preview.displayed_warp && !self.gpu.can_present() {
                return false;
            }
            if self.update_sculpt_volume_warp(warp, timestamp) {
                return true;
            }
            // If the renderer rejects a warp unexpectedly, fall back on the
            // same press snapshot. No live volume updates have changed it.
            self.clear_sculpt_volume();
            self.sculpt_deformation
                .as_mut()
                .expect("the drag was checked")
                .volume_preview = false;
            self.set_fine_region_hold(self.hold_l0_until_release);
            return self.preview_deformation();
        }
        if warp.is_none() && active.last_warp.is_none() {
            return true;
        }
        if warp == active.last_warp && !commit {
            return true;
        }
        let now = Instant::now();
        let preview_due = active
            .last_preview
            .is_none_or(|(_, last)| now.duration_since(last) >= self.deform_preview_interval);
        let blocked = self
            .renderer
            .as_ref()
            .and_then(ClipmapRenderer::stream)
            .is_some_and(|stream| {
                // When fine regions are held, unresolved L0 cells are
                // intentionally deferred until release — don't let them
                // block previews. Only unresolved cells at other levels
                // indicate a real backlog.
                let unresolved = if stream.holds_fine_regions() {
                    stream.has_unresolved_regions_excluding_held()
                } else {
                    stream.has_unresolved_regions()
                };
                stream.queued_revisions() > 0
                    || (self.deform_preview_throttle
                        && (stream.pending_revision().is_some()
                            || if stream.holds_fine_regions() {
                                unresolved && !preview_due
                            } else {
                                unresolved
                            }))
            });
        // Keep the newest target in the gesture until a frame can show it.
        // Never delay the release revision behind the presentation queue.
        if !self.can_queue_sculpt_edit() || (!commit && (blocked || !self.gpu.can_present())) {
            return false;
        }
        let perf_start = self.perf.as_ref().map(Perf::now);
        let after = match warp {
            Some(warp) if active.released => active.stroke.before.appended(warp).consolidated(),
            Some(warp) => active.stroke.before.preview(warp),
            None => active.stroke.before.clone(),
        };
        let session = self
            .session
            .as_mut()
            .expect("the sculpt session was checked");
        if !session.set_deformation(after.clone()) {
            // The operand list changed outside this stroke. Keep the last
            // applied preview as the stroke's snapshot instead of queueing a
            // revision whose map does not match the session.
            self.status = "deformation ended: the sculpt list changed".into();
            self.finish_sculpt_stroke();
            self.sculpt_stroke = false;
            return false;
        }
        let revision = session.freeze();
        let revision_number = revision.number;
        let queue_started = Instant::now();
        let queued = self
            .renderer
            .as_mut()
            .expect("the sculpt renderer was checked")
            .queue_revision(revision.clone());
        self.queue_ms = queue_started.elapsed().as_secs_f64() * 1000.0;
        if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
            perf.edit(
                "edit-enqueue",
                start,
                None,
                revision_number,
                queued,
                self.queue_ms,
            );
        }
        let active = self
            .sculpt_deformation
            .as_mut()
            .expect("the drag was checked");
        if queued {
            active.last_warp = warp;
            active.stroke.after = after;
        } else {
            session.set_deformation(active.stroke.after.clone());
            self.status = "deformation waiting for the renderer".into();
        }
        if queued && !commit {
            active.last_preview = Some((revision_number, Instant::now()));
        }
        if queued && volume_preview {
            if self.update_sculpt_volume_warp(warp, timestamp) {
                self.renderer
                    .as_mut()
                    .expect("the sculpt renderer was checked")
                    .retain_sculpt_volume_for_commit(revision);
                self.sculpt_volume
                    .as_mut()
                    .expect("the volume was captured")
                    .commit_revision = Some(revision_number);
            } else {
                self.clear_sculpt_volume();
            }
        }
        queued
    }

    /// Consume stroke input in order. Deformation samples collapse to the most
    /// recent target; additive/subtractive gestures place sphere dabs from the
    /// live cursor, like the world brush.
    fn follow_dab_path(
        &mut self,
        target: (f64, f64),
        timestamp: Option<f64>,
        invert: bool,
        now: Instant,
    ) {
        if !self.live_dab_stroke() || self.edit_tool.is_deformation() {
            return;
        }
        let spacing = (self.sculpt_radius_px * SCULPT_DAB_SPACING_FRACTION).max(2.);
        let stroke = self.sculpt_dabs.as_mut().unwrap();
        let points = stroke.path.advance(target, spacing);
        if !points.is_empty() {
            stroke.moving_until = Some(now + TURN_QUALITY_HOLD);
        }
        for (x, y) in points {
            if !self.live_dab_stroke() {
                break;
            }
            if self.begin_pick(x, y, timestamp, invert) {
                self.sculpt_last_stamp = Some((x, y));
                self.next_spray = Some(now + SPRAY_INTERVAL);
            }
        }
    }

    fn paint_sculpt(&mut self, frame: &input::FrameInput, now: Instant) -> bool {
        self.sculpt_events
            .extend(frame.sculpt_events.iter().copied());
        if self.session.is_none() {
            self.sculpt_events.clear();
            return false;
        }
        self.refresh_local_target();
        // A mode switch must not reroute a queued part gesture to World.
        if self.project.local.target.is_some() {
            return self.paint_local(frame);
        }
        let mut owns_pointer = self.sculpt_stroke;
        loop {
            if let Some(active) = self.sculpt_deformation.as_mut() {
                while !active.released {
                    match self.sculpt_events.front().copied() {
                        Some(SculptEvent::Move(target, timestamp)) => {
                            active.target = target;
                            active.target_timestamp = Some(timestamp);
                        }
                        Some(SculptEvent::Release(target, timestamp)) => {
                            active.target = target;
                            active.target_timestamp = timestamp.or(active.target_timestamp);
                            active.released = true;
                        }
                        _ => break,
                    }
                    self.sculpt_events.pop_front();
                }
                if !self.preview_deformation() {
                    break;
                }
                if self
                    .sculpt_deformation
                    .as_ref()
                    .is_some_and(|active| active.released)
                {
                    self.finish_sculpt_stroke();
                    self.sculpt_stroke = false;
                    continue;
                }
                break;
            }
            match self.sculpt_events.front().copied() {
                Some(SculptEvent::Press(press)) => {
                    let tool = if press.invert {
                        self.edit_tool.swapped()
                    } else {
                        self.edit_tool
                    };
                    // A pending history command belongs before a new stroke,
                    // including when backpressure delayed it across frames.
                    if !self.sculpt_history_actions.is_empty()
                        || (!tool.is_deformation() && !self.can_queue_sculpt_edit())
                        || (tool.is_deformation()
                            && self.sculpt_volume_enabled
                            && self.symmetry.active().enabled()
                            && !self.sculpt_capture_ready())
                    {
                        owns_pointer = true;
                        break;
                    }
                    self.sculpt_events.pop_front();
                    self.finish_sculpt_stroke();
                    self.sculpt_stroke = if tool.is_deformation() {
                        self.start_deformation(tool, press)
                    } else {
                        self.start_sculpt_dab(
                            press.position.0,
                            press.position.1,
                            Some(press.timestamp),
                            press.invert,
                            now,
                        )
                    };
                    owns_pointer |= self.sculpt_stroke;
                }
                Some(SculptEvent::Move(target, timestamp)) => {
                    self.sculpt_events.pop_front();
                    self.follow_dab_path(target, Some(timestamp), frame.invert, now);
                }
                Some(SculptEvent::Release(target, timestamp)) => {
                    self.sculpt_events.pop_front();
                    self.follow_dab_path(target, timestamp, frame.invert, now);
                    if self.sculpt_stroke {
                        self.finish_sculpt_stroke();
                        self.sculpt_stroke = false;
                    }
                }
                None => break,
            }
        }
        self.sample_sculpt_dab(frame, now);
        owns_pointer
    }

    fn undo_edit(&mut self) {
        if self.is_sculpt() {
            self.undo_sculpt_stroke();
            return;
        }
        if self.pending_stamps.pop().is_some() {
            self.status = "undid buffered stamp".into();
            return;
        }
        let perf_start = self.perf.as_ref().map(Perf::now);
        let revision = {
            let Some(session) = self.session.as_mut() else {
                self.status = "live editing needs a streaming clipmap".into();
                return;
            };
            if !self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::stream)
                .is_some_and(|stream| stream.can_queue_revision())
            {
                self.status = "undo rejected: the stream queue is full".into();
                return;
            }
            if !session.undo() {
                self.status = if self.baked_edits > 0 {
                    format!(
                        "nothing to undo; {} edit(s) are baked into this build",
                        self.baked_edits
                    )
                } else {
                    "nothing to undo".into()
                };
                return;
            }
            session.freeze()
        };
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        let queue_started = Instant::now();
        let revision_number = revision.number;
        let queued = renderer.queue_revision(revision);
        self.queue_ms = queue_started.elapsed().as_secs_f64() * 1000.0;
        if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
            perf.edit(
                "undo-enqueue",
                start,
                None,
                revision_number,
                queued,
                self.queue_ms,
            );
        }
        if queued {
            self.status = "undo queued".into();
        } else {
            self.status = "undo rejected: renderer is not streaming".into();
        }
    }

    /// Keep a history command behind the final revision of the gesture on
    /// which it operates, including when streaming temporarily fills the queue.
    fn apply_sculpt_history_actions(&mut self) {
        if self.sculpt_history_actions.is_empty() {
            return;
        }
        if self.project.local.stroke.is_some() {
            // paint_local seals the gesture before history can pop the layer.
            return;
        }
        if let Some(active) = self.sculpt_deformation.as_mut() {
            // A keyboard undo during a held drag still finalizes the exact
            // target and consolidates the map if required for a later redo.
            active.released = true;
            {
                let mut input = self.input.borrow_mut();
                input.cancel_pointer();
                input.clear_sculpt_events();
            }
            if !self.preview_deformation() {
                return;
            }
            self.finish_sculpt_stroke();
            self.sculpt_stroke = false;
        }
        // Sealing a live brush consumes one queue slot. Check admission
        // again before popping an undo that might need the next slot.
        if self.live_dab_stroke() && self.can_queue_sculpt_edit() {
            self.seal_sculpt_for_history();
        }
        while self.can_queue_sculpt_edit() {
            match self.sculpt_history_actions.pop_front() {
                Some(SculptHistoryAction::Undo) => self.undo_sculpt_stroke(),
                Some(SculptHistoryAction::Redo) => self.redo_edit(),
                None => break,
            }
        }
    }

    /// Interrupt a live gesture for an explicit history command. Its current
    /// applied snapshot becomes the most recent undo step.
    fn seal_sculpt_for_history(&mut self) {
        self.finish_sculpt_stroke();
        self.sculpt_stroke = false;
        self.sculpt_events.clear();
        let mut input = self.input.borrow_mut();
        input.cancel_pointer();
        input.clear_sculpt_events();
    }

    /// Undo one sculpt edit: a sphere dab or a whole deformation gesture.
    fn undo_sculpt_stroke(&mut self) {
        if self.project.preview.is_some() {
            return;
        }
        if !self.can_queue_sculpt_edit() {
            self.status = "undo waiting for the stream queue".into();
            return;
        }
        self.seal_sculpt_for_history();
        let Some(stroke) = self.sculpt_strokes.last() else {
            self.status = "nothing to undo".into();
            return;
        };
        let perf_start = self.perf.as_ref().map(Perf::now);
        let session = self
            .session
            .as_mut()
            .expect("the sculpt session was checked");
        let redo = match stroke {
            SculptStroke::Local(id) => {
                let mut next = self.project.model.clone().expect("local model");
                let Some(edit) = next.pop_local(id) else {
                    return;
                };
                let id = id.clone();
                match self.restore_local(next, &id, &edit) {
                    Ok(_) => {
                        self.sculpt_strokes.pop();
                        self.sculpt_redo.push(SculptRedo::Local(id, edit));
                        self.project.model_edited();
                    }
                    Err(e) => self.project.local.notice = Some(e),
                }
                return;
            }
            SculptStroke::Model(before) => {
                match self.replace_shape(before.clone()) {
                    Ok(after) => {
                        self.sculpt_strokes.pop();
                        self.sculpt_redo.push(SculptRedo::Model(after));
                        self.project.model_edited();
                    }
                    Err(e) => self.status = e,
                }
                return;
            }
            SculptStroke::Dab { handle } => {
                let Some((op, node)) = session.edit(*handle) else {
                    self.status = "undo rejected: the dab is not in the session".into();
                    return;
                };
                let node = node.clone();
                let material = session.edit_material(*handle).flatten();
                if !session.undo() {
                    self.status = "undo rejected".into();
                    return;
                }
                SculptRedo::Dab {
                    edit: (op, node, material),
                }
            }
            SculptStroke::Deformation(stroke) => {
                if !session.set_deformation(stroke.before.clone()) {
                    self.status = "undo rejected: the sculpt list changed".into();
                    return;
                }
                SculptRedo::Deformation(DeformationStroke {
                    before: stroke.before.clone(),
                    after: stroke.after.clone(),
                })
            }
        };
        let revision = session.freeze();
        let revision_number = revision.number;
        let queue_started = Instant::now();
        let queued = self
            .renderer
            .as_mut()
            .expect("the sculpt renderer was checked")
            .queue_revision(revision);
        self.queue_ms = queue_started.elapsed().as_secs_f64() * 1000.0;
        if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
            perf.edit(
                "undo-enqueue",
                start,
                None,
                revision_number,
                queued,
                self.queue_ms,
            );
        }
        if !queued {
            self.status = "undo rejected: renderer is not streaming".into();
            return;
        }
        self.project.model_edited();
        self.sculpt_strokes.pop();
        self.sculpt_redo.push(redo);
        self.status = "undo queued".into();
    }

    fn redo_edit(&mut self) {
        if self.project.preview.is_some() {
            return;
        }
        if !self.is_sculpt() {
            return;
        }
        if !self.can_queue_sculpt_edit() {
            self.status = "redo waiting for the stream queue".into();
            return;
        }
        self.seal_sculpt_for_history();
        let Some(entry) = self.sculpt_redo.pop() else {
            self.status = "nothing to redo".into();
            return;
        };
        let perf_start = self.perf.as_ref().map(Perf::now);
        let session = self
            .session
            .as_mut()
            .expect("the sculpt session was checked");
        let (stroke, rejected) = match entry {
            SculptRedo::Local(id, edit) => {
                let next = self
                    .project
                    .model
                    .as_ref()
                    .expect("local model")
                    .sculpted(&id, std::slice::from_ref(&edit));
                match next.and_then(|m| self.restore_local(m, &id, &edit)) {
                    Ok(_) => {
                        self.sculpt_strokes.push(SculptStroke::Local(id));
                        self.project.model_edited();
                    }
                    Err(e) => {
                        self.sculpt_redo.push(SculptRedo::Local(id, edit));
                        self.project.local.notice = Some(e);
                    }
                }
                return;
            }
            SculptRedo::Model(after) => {
                match self.replace_shape(after.clone()) {
                    Ok(before) => {
                        self.sculpt_strokes.push(SculptStroke::Model(before));
                        self.project.model_edited();
                    }
                    Err(e) => {
                        self.sculpt_redo.push(SculptRedo::Model(after));
                        self.status = e;
                    }
                }
                return;
            }
            SculptRedo::Dab { edit } => {
                let (op, node, material) = edit;
                let handle = session.add_with_material(op, node, material);
                (Some(SculptStroke::Dab { handle }), None)
            }
            SculptRedo::Deformation(stroke) => {
                if session.set_deformation(stroke.after.clone()) {
                    (Some(SculptStroke::Deformation(stroke)), None)
                } else {
                    (None, Some(SculptRedo::Deformation(stroke)))
                }
            }
        };
        let Some(stroke) = stroke else {
            self.sculpt_redo.extend(rejected);
            self.status = "redo rejected: the sculpt list changed".into();
            return;
        };
        let revision = session.freeze();
        let revision_number = revision.number;
        let queue_started = Instant::now();
        let queued = self
            .renderer
            .as_mut()
            .expect("the sculpt renderer was checked")
            .queue_revision(revision);
        self.queue_ms = queue_started.elapsed().as_secs_f64() * 1000.0;
        if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
            perf.edit(
                "redo-enqueue",
                start,
                None,
                revision_number,
                queued,
                self.queue_ms,
            );
        }
        if !queued {
            self.status = "redo rejected: renderer is not streaming".into();
            return;
        }
        self.project.model_edited();
        self.sculpt_strokes.push(stroke);
        self.status = "redo queued".into();
    }

    fn paint_brush(&mut self, frame: &input::FrameInput, now: Instant) {
        if matches!(self.edit_tool, EditTool::Off | EditTool::CutPipe) {
            self.next_spray = None;
            self.flush_stamps();
            return;
        }
        let held = frame.brush_held.filter(|_| !frame.fast);
        if let Some(press) = &frame.brush_press {
            self.next_spray = held.map(|_| now + SPRAY_INTERVAL);
            self.flush_stamps();
            if self.pending_stamps.is_empty() {
                let (x, y) = press.position;
                self.begin_pick(x, y, Some(press.timestamp), frame.invert);
            } else {
                self.status = "edit rejected: the stream queue is full".into();
            }
        } else if let Some((x, y)) = held {
            let Some(stream) = self.renderer.as_ref().and_then(ClipmapRenderer::stream) else {
                return;
            };
            let queued_revisions = stream.queued_revisions();
            let queue_empty = queued_revisions == 0;
            let edit_in_flight = stream.pending_revision().is_some();
            // Sample the live cursor after the active brush edit publishes.
            // Explicit presses can still enter the authored queue immediately.
            let can_stamp = queue_empty
                && (!self.wait_for_stroke_edit || !edit_in_flight)
                && self.pending_stamps.len() < STROKE_BATCH_SIZE;
            if self.next_spray.is_some_and(|next| now >= next) {
                if can_stamp {
                    // Leave room for the stream to keep up and aim each new stamp
                    // at the current cursor instead of banking missed intervals.
                    self.next_spray = Some(now + SPRAY_INTERVAL);
                    self.begin_pick(x, y, None, frame.invert);
                } else if let Some(perf) = &self.perf {
                    let at = perf.now();
                    perf.span(
                        "stroke-backpressure",
                        at,
                        at,
                        &[
                            ("activeEdit", f64::from(edit_in_flight)),
                            ("queuedRevisions", queued_revisions as f64),
                            ("pendingStamps", self.pending_stamps.len() as f64),
                        ],
                    );
                }
            }
            // Collect stamps only while an edit is already occupying the
            // stream. An available stream gets the current stamps immediately.
            if queue_empty && (!edit_in_flight || self.pending_stamps.len() >= STROKE_BATCH_SIZE) {
                self.flush_stamps();
            }
        } else {
            self.next_spray = None;
            self.flush_stamps();
        }
    }

    fn flush_stamps(&mut self) {
        if self.pending_stamps.is_empty()
            || !self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::stream)
                .is_some_and(|stream| stream.can_queue_revision())
        {
            return;
        }
        let stamps = std::mem::take(&mut self.pending_stamps);
        if self.queue_stamps(&stamps, false).is_none() {
            self.status = "stroke batch rejected".into();
        }
    }

    fn composed_edits(&self) -> Option<EditList> {
        let mut list = self.session.as_ref()?.composed_list();
        for stamp in &self.pending_stamps {
            let material = stamp
                .material
                .map(|material| list.add_material(material))
                .transpose()
                .ok()
                .flatten();
            list.push_with_material(stamp.op, stamp.node.clone(), material);
        }
        Some(list)
    }

    fn selected_material(&self) -> Option<Material> {
        match self.material_preset {
            0 => None,
            index if index <= sdf_core::EDITOR_MATERIAL_PRESETS.len() => {
                Some(sdf_core::EDITOR_MATERIAL_PRESETS[index - 1].1)
            }
            _ => Some(self.custom_material),
        }
    }

    /// The material shown in the edit controls. While the brush is set to
    /// inherit, this is the custom draft that an edit would activate.
    fn material_editor_material(&self) -> Material {
        self.selected_material().unwrap_or(self.custom_material)
    }

    /// Edit the custom material. Editing a preset or the inherited state forks
    /// the current values into the custom slot and switches the brush to it.
    fn edit_custom_material(&mut self, edit: impl FnOnce(&mut Material)) {
        if self.material_preset != MATERIAL_CUSTOM {
            self.custom_material = self.material_editor_material();
            self.material_preset = MATERIAL_CUSTOM;
        }
        edit(&mut self.custom_material);
        self.custom_material.metalness = self.custom_material.metalness.clamp(0.0, 1.0);
        self.custom_material.roughness = self.custom_material.roughness.clamp(0.0, 1.0);
    }

    /// Push the active material into both material panels immediately. The
    /// periodic HUD update also calls this, but controls should react in the
    /// same frame as a select or slider change.
    fn sync_material_ui(&self) {
        let preset = self.material_preset.to_string();
        if self.hud.material_select.value() != preset {
            self.hud.material_select.set_value(&preset);
        }
        if self.hud.sculpt_material.value() != preset {
            self.hud.sculpt_material.set_value(&preset);
        }
        if self.hud.sculpt_m_material.value() != preset {
            self.hud.sculpt_m_material.set_value(&preset);
        }
        self.hud
            .sync_sculpt_material(self.material_preset, &self.custom_material, self.edit_tool);
        let material = self.material_editor_material();
        self.hud.material_editor.sync(material);
        self.hud.sculpt_material_editor.sync(material);
        self.hud.sculpt_m_material_editor.sync(material);
    }

    /// Aim through an explicit camera/output mapping at a CSS-pixel position.
    ///
    /// Sculpt strokes capture this mapping when they start, so later camera or
    /// viewport changes cannot reinterpret centerline samples from an earlier
    /// frame.
    fn pick_ray_for(&self, view: &SculptView, x: f64, y: f64) -> Option<sdf_core::Ray> {
        let output = view.output;
        let (width, height) = output.size;
        let (canvas_width, canvas_height) = view.canvas;
        if canvas_width <= 0.0 || canvas_height <= 0.0 {
            return None;
        }
        let (shown_width, shown_height) = if output.fill_viewport {
            (canvas_width, canvas_height)
        } else {
            let scale = (canvas_width / f64::from(width)).min(canvas_height / f64::from(height));
            (f64::from(width) * scale, f64::from(height) * scale)
        };
        let origin_x = (canvas_width - shown_width) * 0.5;
        let origin_y = (canvas_height - shown_height) * 0.5;
        if x < origin_x
            || y < origin_y
            || x >= origin_x + shown_width
            || y >= origin_y + shown_height
        {
            return None;
        }
        let px = ((x - origin_x) / shown_width * f64::from(width)).floor();
        let py = ((y - origin_y) / shown_height * f64::from(height)).floor();
        Some(view.camera.ray(
            (px.min(f64::from(width - 1)) + 0.5) / f64::from(width),
            (py.min(f64::from(height - 1)) + 0.5) / f64::from(height),
            output.aspect,
        ))
    }

    /// Aim through the displayed image at a position in CSS pixels.
    fn pick_ray(&self, x: f64, y: f64) -> Option<sdf_core::Ray> {
        let canvas_width = self.canvas.client_width() as f64;
        let canvas_height = self.canvas.client_height() as f64;
        // While the pointer is locked there is no cursor position; stamp at
        // the centre of the view like a first-person crosshair.
        let (x, y) = if self.pointer_locked {
            (canvas_width * 0.5, canvas_height * 0.5)
        } else {
            (x, y)
        };
        let view = SculptView {
            camera: self.last_camera,
            output: self.last_output,
            canvas: (canvas_width, canvas_height),
        };
        self.pick_ray_for(&view, x, y)
    }

    /// Surface point under a CSS-pixel press, traced once when an orbit drag
    /// starts so the drag swings around it. `None` when the ray misses (or
    /// there is no scene to trace), which keeps the turntable orbit around the
    /// camera target.
    fn orbit_pivot_at(&mut self, x: f64, y: f64) -> Option<Vec3> {
        let ray = self.pick_ray(x, y)?;
        // Same source order as the sculpt cursor ring: the newest known
        // revision, else the plain scene field when nothing is streaming.
        let latest = self
            .renderer
            .as_ref()
            .and_then(ClipmapRenderer::stream)
            .and_then(|stream| {
                stream
                    .last_queued_revision()
                    .or_else(|| stream.pending_revision())
                    .or_else(|| stream.published_revision())
            });
        match latest {
            Some(revision) => self
                .sculpt_picker
                .trace(revision, ray)
                .map(|(_, point)| point),
            None => self
                .scene_field
                .as_ref()
                .and_then(|node| node.trace_deformed(&ray).map(|(_, point)| point)),
        }
    }

    /// The camera/view snapshot a new sculpt stroke is interpreted with.
    fn sculpt_view(&self) -> SculptView {
        SculptView {
            camera: self.last_camera,
            output: self.last_output,
            canvas: (
                self.canvas.client_width() as f64,
                self.canvas.client_height() as f64,
            ),
        }
    }

    /// Trace the cursor ray for a brush stamp.
    ///
    /// Returns whether the ray reached a surface. The sculpt workspace treats
    /// a miss on the initial press as the start of an orbit gesture.
    fn begin_pick(&mut self, x: f64, y: f64, pointer_timestamp: Option<f64>, invert: bool) -> bool {
        let tool = if invert {
            self.edit_tool.swapped()
        } else {
            self.edit_tool
        };
        let Some(op) = tool.op(self.brush, self.smoothness) else {
            self.status = "edit is off".into();
            return false;
        };
        let Some(ray) = self.pick_ray(x, y) else {
            self.status = format!(
                "brush position {x:.0},{y:.0} is outside the rendered view on the {}x{} canvas",
                self.canvas.client_width(),
                self.canvas.client_height()
            );
            return false;
        };
        let perf_start = self.perf.as_ref().map(Perf::now);
        let latest = self
            .renderer
            .as_ref()
            .and_then(ClipmapRenderer::stream)
            .and_then(|stream| {
                stream
                    .last_queued_revision()
                    .or_else(|| stream.pending_revision())
                    .or_else(|| stream.published_revision())
            });
        let Some(revision) = latest else {
            self.status = "live editing needs a streaming clipmap".into();
            return false;
        };
        let sculpt = self.is_sculpt();
        // Sculpt caches against the actual press snapshot. Buffered world
        // stamps are mutable until they are assigned a revision.
        let stable_ray =
            (!sculpt && self.pending_stamps.is_empty()).then_some((revision.number, ray));
        if pointer_timestamp.is_none() && stable_ray.is_some() && stable_ray == self.last_brush_miss
        {
            if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
                perf.span("stroke-miss-reused", start, perf.now(), &[]);
            }
            return false;
        }
        let started = Instant::now();
        // Below 100% strength a sculpt dab needs the surface normal at the
        // pick to sink (add) or raise (cut) its sphere. Full strength skips
        // the extra field evaluations, and non-sculpt dabs never compute it.
        let mut normal = Vec3::ZERO;
        let hit = if sculpt {
            let base = self
                .sculpt_dabs
                .as_ref()
                .map_or(revision, |dabs| &dabs.base);
            let hit = self.sculpt_picker.trace(base, ray);
            if self.brush_strength < 1.0 {
                if let Some((_, point)) = hit {
                    normal = dab::surface_normal(&base.scene, point);
                }
            }
            hit
        } else {
            trace_scene(&ray, revision.lipschitz.max(1.0), |point| {
                self.pending_stamps
                    .iter()
                    .fold(revision.scene.eval(point), |acc, stamp| {
                        stamp.op.fold(acc, stamp.node.eval(point))
                    })
            })
        };
        let pick_ms = started.elapsed().as_secs_f64() * 1000.0;
        if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
            let fine_slot = hit.and_then(|(_, point)| {
                let stream = self.renderer.as_ref()?.stream()?;
                let level = stream.clipmap().level(0)?;
                let cell = level.brick_index(level.brick_coords(point)?) as usize;
                stream.published_cells(0)?.get(cell).copied()
            });
            perf.span(
                "pick",
                start,
                perf.now(),
                &[
                    ("hit", f64::from(hit.is_some())),
                    ("traceMs", pick_ms),
                    ("reused", f64::from(sculpt && self.sculpt_picker.reused)),
                    ("fromPointer", f64::from(pointer_timestamp.is_some())),
                    (
                        "fineUnresolved",
                        f64::from(fine_slot == Some(sdf_core::UNRESOLVED_SLOT)),
                    ),
                ],
            );
        }
        if self
            .actors
            .as_ref()
            .and_then(|demo| demo.nearest_presented(&ray))
            .is_some_and(|actor_t| hit.is_none_or(|(terrain_t, _)| actor_t < terrain_t))
        {
            self.status = "brush: aim at terrain past the moving object".into();
            return false;
        }
        if self
            .shooter
            .nearest(&ray)
            .is_some_and(|ball_t| hit.is_none_or(|(terrain_t, _)| ball_t < terrain_t))
        {
            self.status = "brush: aim at terrain past the ball".into();
            return false;
        }
        let Some((_, centre)) = hit else {
            self.last_brush_miss = stable_ray;
            self.status = format!("edit: the brush ray missed ({pick_ms:.0} ms pick)");
            return false;
        };
        if sculpt {
            let symmetry = self.symmetry.active();
            if self.sculpt_dabs.is_none() {
                let base = Arc::clone(revision);
                let live = self.live_dabs
                    && self.sculpt_volume_enabled
                    && self.selected_material().is_none()
                    && !base.list.has_explicit_materials()
                    && self
                        .renderer
                        .as_mut()
                        .is_some_and(|r| r.begin_dab_preview(&base, symmetry));
                if live {
                    self.sculpt_volume = None;
                }
                self.sculpt_dabs = Some(SculptDabStroke {
                    base,
                    symmetry,
                    path: dab::StrokePath::new((x, y)),
                    moving_until: None,
                    batch: live.then(Vec::new),
                    pacing: PreviewPacing::default(),
                });
            }
            self.sculpt_radius_px = self.brush_radius_px(centre);
        }
        // Capture the material at the picked surface before the strength
        // offset. Every authored-example dab carries this material with its
        // geometry, even when it extends past other parts of the sculpture.
        let material = if matches!(op, EditOp::Union | EditOp::SmoothUnion { .. }) {
            self.selected_material().or_else(|| {
                if !self.scene.is_sculpt_example() {
                    return None;
                }
                let base = &self.sculpt_dabs.as_ref()?.base;
                base.list.dominant_material_at(centre)
            })
        } else {
            None
        };
        // Below 100% strength the dab displaces the surface by
        // strength * radius instead of a full hemisphere: a lower hill for
        // add, a shallower indentation for cut. `normal` stays zero outside
        // the sculpt workspace, which leaves those dabs at full strength.
        let centre = dab::strength_dab_centre(
            centre,
            normal,
            self.brush,
            self.brush_strength,
            op.is_subtract(),
        );
        self.apply_sphere(op, centre, material, pick_ms, pointer_timestamp, perf_start);
        true
    }

    fn apply_sphere(
        &mut self,
        op: EditOp,
        centre: Vec3,
        material: Option<Material>,
        pick_ms: f64,
        pointer_timestamp: Option<f64>,
        perf_start: Option<f64>,
    ) {
        let radius = self.brush;
        let stamp = BrushStamp {
            op,
            node: if self.is_sculpt() {
                Node::mirrored_sphere(self.active_symmetry(), centre, radius)
            } else {
                Node::translate(centre, Node::sphere(radius))
            },
            perf_start,
            pointer_timestamp,
            material,
        };
        if self.live_dab_stroke() {
            if let (Some(renderer), Some(stroke)) = (&mut self.renderer, &self.sculpt_dabs) {
                if renderer.dab_preview_full() {
                    let mut list = stroke.base.list.clone();
                    for dab in stroke.batch.as_ref().unwrap() {
                        list.push(dab.op, dab.node.clone());
                    }
                    renderer.rebase_dab_preview(&list);
                }
            }
            if material.is_none()
                && self
                    .renderer
                    .as_mut()
                    .is_some_and(|r| r.preview_dab(centre, radius, op))
            {
                let batch = self.sculpt_dabs.as_mut().unwrap().batch.as_mut().unwrap();
                batch.push(stamp);
                if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
                    self.dab_inputs.push(
                        pointer_timestamp
                            .filter(|&t| t >= 0. && t <= start)
                            .unwrap_or(start),
                    );
                    perf.span(
                        "dab-preview",
                        start,
                        perf.now(),
                        &[("count", batch.len() as f64)],
                    );
                }
                self.sculpt_trace = None;
                self.note_stamp(op, centre, radius, pick_ms);
                return;
            }
            self.flush_dab_batch();
        }
        let accepted = if self.batch_strokes && pointer_timestamp.is_none() && !self.is_sculpt() {
            self.pending_stamps.push(stamp);
            true
        } else {
            self.queue_stamps(&[stamp], false).is_some()
        };
        if accepted {
            self.note_stamp(op, centre, radius, pick_ms);
        } else {
            self.status = "edit rejected: the stream queue is full".into();
        }
    }

    /// Append stamps in order and return their stable edit handles. Each
    /// sculpt dab is recorded as its own undo step.
    fn queue_stamps(
        &mut self,
        stamps: &[BrushStamp],
        retain_dabs: bool,
    ) -> Option<Vec<EditHandle>> {
        let renderer = self.renderer.as_mut()?;
        if !renderer
            .stream()
            .is_some_and(|stream| stream.can_queue_revision())
        {
            return None;
        }
        let perf_start = self.perf.as_ref().map(Perf::now);
        let (handles, revision) = {
            let session = self.session.as_mut()?;
            let mut handles = Vec::with_capacity(stamps.len());
            for stamp in stamps {
                let material = match stamp.material {
                    Some(material) => Some(session.add_material(material).ok()?),
                    None => None,
                };
                handles.push(session.add_with_material(stamp.op, stamp.node.clone(), material));
            }
            (handles, session.freeze())
        };
        let queue_started = Instant::now();
        let revision_number = revision.number;
        let queued = renderer.queue_revision(revision.clone());
        if queued && retain_dabs {
            renderer.retain_sculpt_volume_for_commit(revision);
        }
        self.queue_ms = queue_started.elapsed().as_secs_f64() * 1000.0;
        if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
            perf.edit(
                "edit-enqueue",
                start,
                stamps.first().and_then(|stamp| stamp.pointer_timestamp),
                revision_number,
                queued,
                self.queue_ms,
            );
            if queued {
                for stamp in stamps {
                    if let Some(start) = stamp.perf_start {
                        let sampled = stamp
                            .pointer_timestamp
                            .filter(|time| *time >= 0.0 && *time <= start)
                            .unwrap_or(start);
                        perf.stamp(revision_number, sampled);
                    }
                }
            }
        }
        if !queued {
            if let Some(session) = self.session.as_mut() {
                for _ in stamps {
                    session.undo();
                }
            }
            return None;
        }
        if self.is_sculpt() {
            self.record_sculpt_dabs(&handles);
        }
        Some(handles)
    }

    fn note_stamp(&mut self, op: EditOp, centre: Vec3, radius: f64, pick_ms: f64) {
        set_global(
            "__sdfPick",
            &JsValue::from_str(&format!(
                "centre {:.2},{:.2},{:.2} pick {pick_ms:.0} ms",
                centre.x, centre.y, centre.z
            )),
        );
        let smooth_note = if self.edit_tool.is_smooth() {
            format!(" · smooth {:.0}%", self.smoothness * 100.0)
        } else {
            String::new()
        };
        self.status = format!(
            "{} at {:.1}, {:.1}, {:.1} · r {:.2} m{smooth_note} · pick {pick_ms:.0} ms",
            match op {
                EditOp::Subtract => "cut sphere",
                EditOp::SmoothUnion { .. } => "smooth union",
                EditOp::SmoothSubtract { .. } => "smooth subtract",
                _ => "added sphere",
            },
            centre.x,
            centre.y,
            centre.z,
            radius,
        );
    }

    /// Rebase the authored session if the stream rejected a queued revision.
    fn sync_edit_failure(&mut self) {
        self.sync_model_publication();
        let Some(reason) = self
            .renderer
            .as_ref()
            .and_then(|renderer| renderer.failed_reason().map(str::to_owned))
        else {
            return;
        };
        let published = self
            .renderer
            .as_ref()
            .and_then(|renderer| renderer.published_revision_ref());
        if let Some(pending) = self.project.pending_base.take() {
            log::warn!("model forced rebuild: {reason}");
            // The full rebuild needs no simultaneous old and new atlas slots.
            // Preserve the accepted edit and history even under slot pressure.
            if let (Some(target), Some(current)) =
                (self.project.model.clone(), self.session.as_mut())
            {
                let mut staged = current.clone();
                let revision = staged.freeze();
                let preview = self.renderer.as_ref().and_then(|renderer| {
                    pending.rebuild_preview(renderer, &target, revision.clone())
                });
                if self
                    .build_scene(true, None, Some((target, revision)))
                    .is_ok()
                {
                    if let (Some(renderer), Some(preview)) = (&mut self.renderer, preview) {
                        renderer.restore_committed_preview(preview);
                    }
                    self.session = Some(staged);
                    return;
                }
            }
            let model = pending.before;
            self.restart_edit_worker(self.scene, Some(model.to_json()), model.part_ids().count());
            self.project.model = Some(model);
            self.session = Some(pending.previous);
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.clear_sculpt_volume();
            }
            self.sculpt_trace = None;
        }
        let restored = match (published, self.session.as_mut()) {
            (Some(published), Some(session)) => session.restore_from_revision(&published),
            _ => false,
        };
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.clear_failed_reason();
            renderer.clear_sculpt_volume();
        }
        self.pending_stamps.clear();
        self.next_spray = None;
        self.sculpt_stroke = false;
        self.sculpt_radius_px = 0.0;
        self.sculpt_last_stamp = None;
        self.project.local.stroke = None;
        self.sculpt_dabs = None;
        self.dab_inputs.clear();
        self.sculpt_deformation = None;
        self.stop_model_drag();
        self.clear_sculpt_volume();
        self.set_fine_region_hold(false);
        self.sculpt_events.clear();
        self.sculpt_history_actions.clear();
        self.input.borrow_mut().cancel_pointer();
        self.input.borrow_mut().clear_sculpt_events();
        self.sculpt_strokes.clear();
        self.sculpt_redo.clear();
        if restored && self.is_sculpt() {
            self.project.model_edited();
        }
        self.status = if restored {
            format!("edit failed: {reason} · rebased on the published revision")
        } else {
            format!("edit failed: {reason}")
        };
    }

    fn restart_edit_worker(
        &mut self,
        scene: SceneId,
        source: Option<String>,
        generated_base_len: usize,
    ) {
        let streaming = self.streaming;
        let sculpt = scene.is_sculpt();
        if streaming && sculpt {
            if let (Some(worker), Some(source)) = (&mut self.edit_worker, &source) {
                if worker.rebind(source, generated_base_len, self.perf.as_ref()) {
                    return;
                }
            }
        }
        self.edit_worker = None;
        if let Some(worker_url) = self.edit_worker_url.as_deref().filter(|_| streaming) {
            let edit_workers = input::query_param("perf_edit_workers")
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or_else(|| {
                    if !sculpt {
                        return 1;
                    }
                    let cores = web_sys::window()
                        .map(|window| window.navigator().hardware_concurrency())
                        .unwrap_or(0.0) as usize;
                    if cores == 0 {
                        4
                    } else {
                        cores.saturating_sub(2).clamp(2, 8).min(cores)
                    }
                });
            let app = self.self_ref.clone();
            let on_plan_ready = move || {
                let Some(app) = app.upgrade() else { return };
                let Ok(mut app) = app.try_borrow_mut() else {
                    return;
                };
                if let Some(next_frame_at) = app.next_frame_at {
                    app.run_background_stream(next_frame_at);
                }
            };

            match BrowserEditWorker::new(
                worker_url,
                source.as_deref().unwrap_or(scene.label()),
                generated_base_len,
                edit_workers,
                self.perf.as_ref(),
                on_plan_ready,
            ) {
                Ok(worker) => self.edit_worker = Some(worker),
                Err(error) => log::warn!("edit worker could not start: {error:?}"),
            }
        }
    }

    fn rebuild(&mut self, preserve_history: bool) -> Result<(), String> {
        self.rebuild_project(preserve_history, None)
    }

    fn rebuild_project(
        &mut self,
        preserve_history: bool,
        opening: Option<projects::Opening>,
    ) -> Result<(), String> {
        self.build_scene(preserve_history, opening, None)
    }

    fn build_scene(
        &mut self,
        preserve_history: bool,
        mut opening: Option<projects::Opening>,
        replacement: Option<(sdf_core::model::Model, sdf_core::RevisionRef)>,
    ) -> Result<(), String> {
        let preserved_revision = if let Some((_, revision)) = &replacement {
            Some(revision.clone())
        } else if preserve_history {
            let revision = self
                .renderer
                .as_ref()
                .and_then(ClipmapRenderer::published_revision_ref)
                .ok_or("missing sculpt revision for LOD rebuild")?;
            if self.session.as_ref().map(EditSession::number) != Some(revision.number) {
                return Err("sculpt session has unpublished edits".into());
            }
            Some(revision)
        } else {
            None
        };
        let perf_start = self.perf.as_ref().map(Perf::now);
        // A release can force a full rebuild while the user is already
        // brushing the new pose. Those queued gestures belong to the same
        // document and must survive the renderer replacement.
        let keep_input = preserve_history && replacement.is_some() && !self.sculpt_stroke;
        if !keep_input {
            self.input.borrow_mut().cancel_pointer();
            self.sculpt_events.clear();
            self.sculpt_history_actions.clear();
            self.input.borrow_mut().clear_sculpt_events();
        }
        self.next_spray = None;
        self.sculpt_stroke = false;
        self.sculpt_radius_px = 0.0;
        self.sculpt_last_stamp = None;
        self.project.local.stroke = None;
        self.sculpt_dabs = None;
        self.dab_inputs.clear();
        self.sculpt_deformation = None;
        self.stop_model_drag();
        self.clear_sculpt_volume();
        self.set_fine_region_hold(false);
        self.last_brush_miss = None;
        let started = Instant::now();
        let scene = self.pending_scene.take().unwrap_or(self.scene);
        let quality = self.pending_quality.take().unwrap_or(self.quality);
        // The first build has no previous camera to keep, so treat it as a
        // scene change even though `self.scene` already names it.
        let scene_changed = opening.is_some() || !self.built || scene != self.scene;
        let restored_view = opening.as_ref().and_then(|o| o.view);
        let background = if scene_changed {
            opening
                .as_ref()
                .map_or_else(|| projects::default_background(scene), |o| o.background)
        } else {
            self.project.background
        };
        let (width, height) = self.quality_dims(quality);

        let mut loaded = scenes::load(scene)?;
        if input::query_param("perf_no_materials").as_deref() == Some("1") {
            // A/B profiling switch: keep the geometry, drop explicit materials.
            loaded.list.clear_materials();
            loaded.node = loaded.list.to_node();
        }
        let model = if let Some((model, _)) = replacement {
            Some(model)
        } else if scene_changed {
            opening.as_mut().and_then(|o| o.model.take())
        } else {
            self.project.model.clone()
        };
        let generated_base_len = model
            .as_ref()
            .map_or_else(|| loaded.list.len(), |m| m.part_ids().count());
        // Keeping the same scene while changing the output size must not throw
        // away authored edits: rebuild from the composed list. Undo history is
        // dropped because the new renderer's revision 0 is the composed base.
        if let Some(list) = opening.as_mut().and_then(|o| o.list.take()) {
            loaded.node = list.to_node();
            loaded.list = list;
        } else if let Some(revision) = &preserved_revision {
            loaded.node = revision.scene.clone();
            loaded.list = revision.list.clone();
        } else if !scene_changed {
            if let Some(composed) = self.composed_edits() {
                loaded.node = composed.to_node();
                loaded.list = composed;
            }
        }
        let world = loaded.world.clone();
        let bounds = loaded.node.aabb();
        let lipschitz = loaded.node.lipschitz().max(1.0);

        let example = match scene {
            SceneId::Example(name) => name,
            _ => "",
        };
        let cake_world = example == CAKE_WORLD_NAME || scene == SceneId::CakeMesh;
        let sculpt = scene.is_sculpt();
        let three_uprights = example == three_uprights::NAME;
        let streaming = self.stream_enabled && (world.is_some() || cake_world || sculpt);
        let walk_pose = example_walk_pose(example);
        let compact_cake_spawn =
            cake_world && self.autopilot == 0.0 && self.input.borrow().compact_controls();
        let pose = walk_pose
            .filter(|_| compact_cake_spawn)
            .or_else(|| {
                world
                    .as_ref()
                    .and_then(|world| pick_pose(&world.poses, self.pose_name.as_deref()).copied())
            })
            .or_else(|| match scene {
                SceneId::CakeMesh => Some(mesh_csg::cake_mesh_pose(self.pose_name.as_deref())),
                SceneId::Materials => Some(sdf_core::examples::MATERIAL_SHOWCASE_POSE),
                _ => example_pose(example),
            });
        let focus_eye = if scene_changed {
            walk_pose
                .filter(|_| self.player.is_some())
                .or(pose)
                .map(|pose| pose.eye)
                .unwrap_or_else(|| self.camera.eye())
        } else {
            self.camera.eye()
        };
        let sculpt_base_extent = if scene.is_sculpt_example() {
            SCULPT_EXAMPLE_STREAM_BASE_EXTENT
        } else {
            SCULPT_STREAM_BASE_EXTENT
        };
        let extra_levels = if sculpt && streaming {
            self.lod.extra_levels()
        } else {
            0
        };
        let mut initial_surface_distance = None;
        let sculpt_focus = (sculpt && streaming).then(|| {
            let camera = if let Some((camera, _)) = restored_view {
                camera
            } else if scene_changed {
                let mut camera = OrbitCamera::default();
                if let Some(pose) = pose {
                    camera.look_from(pose.eye, pose.target);
                } else {
                    camera.frame(bounds);
                }
                if self.pose_name.is_none() && self.input.borrow().compact_controls() {
                    camera.frame(bounds);
                    camera.target.x = 0.0;
                }
                camera
            } else {
                self.camera
            };
            let hit = loaded
                .node
                .trace_deformed(&Ray::new(camera.eye(), camera.forward()));
            initial_surface_distance = hit.map(|(distance, _)| distance);
            camera.sculpt_focus(initial_surface_distance)
        });
        let (clipmap_config, focus) = match &world {
            Some(world) => (
                ClipmapConfig {
                    base_extent: world.clipmap_base_extent,
                    levels: world.clipmap_levels,
                    coverage: Coverage::RingRegions(if streaming {
                        input::query_param("perf_camera_regions")
                            .and_then(|value| value.parse::<u32>().ok())
                            .filter(|levels| matches!(levels, 1 | 2))
                            .unwrap_or(world.stream_region_levels)
                    } else {
                        1
                    }),
                    ..ClipmapConfig::default()
                },
                focus_eye,
            ),
            None if cake_world && streaming => (
                ClipmapConfig {
                    base_extent: CAKE_WORLD_STREAM_BASE_EXTENT,
                    levels: CAKE_WORLD_STREAM_LEVELS,
                    coverage: Coverage::RingRegions(1),
                    ..ClipmapConfig::default()
                },
                focus_eye,
            ),
            None if sculpt && streaming => (
                ClipmapConfig {
                    base_extent: sculpt_base_extent / 2f64.powi(extra_levels as i32),
                    levels: SCULPT_STREAM_LEVELS + extra_levels,
                    coverage: Coverage::RingRegions(self.lod.region_levels()),
                    ..ClipmapConfig::default()
                },
                sculpt_focus.unwrap_or_else(|| bounds.center()),
            ),
            None if cake_world => (
                ClipmapConfig {
                    base_extent: CAKE_WORLD_CLIPMAP_EXTENT,
                    levels: 1,
                    ..ClipmapConfig::default()
                },
                bounds.center(),
            ),
            None => sdf_core::fitted(
                &bounds,
                focus_eye,
                sdf_core::clipmap::DEFAULT_LEVEL_COUNT,
                Coverage::Ring,
            ),
        };

        // The generated terrain worlds need a 512³ atlas. Cake World fits in
        // the smaller atlas even with all six levels enabled.
        let requested_atlas = if let SceneId::MeshCsg(fixture) = scene {
            fixture.atlas_side()
        } else if world.is_some() {
            WORLD_ATLAS_SIDE
        } else if extra_levels > 0 {
            // Reserve room for the added window and copy-on-write edits.
            384
        } else if scene.is_sculpt_example() {
            SCULPT_EXAMPLE_ATLAS_SIDE
        } else if sculpt {
            SCULPT_CLAY_ATLAS_SIDE
        } else {
            384
        };
        let limits = self.gpu.device.limits();
        let atlas_side = atlas_side_for_limits(&limits, requested_atlas)
            .ok_or_else(|| "adapter cannot hold a brick atlas".to_string())?;
        let capacity = atlas_capacity(atlas_side);

        let plan_started = Instant::now();
        let distance_hold = if extra_levels > 0 {
            self.lod
                .distance_held_levels(initial_surface_distance, extra_levels) as usize
        } else {
            0
        };
        let mut levels = clipmap_config.levels;
        let plan = loop {
            let config = ClipmapConfig {
                levels,
                ..clipmap_config
            };
            let clipmap =
                Clipmap::around(config, focus).map_err(|error| format!("clipmap: {error}"))?;
            // Start with complete parent coverage. The streaming planner
            // fills unresolved regional cells under its normal frame budget.
            // Only explicit distance gates should keep those cells on hold.
            let deferred = if sculpt && streaming {
                clipmap.region_levels()
            } else {
                0
            };
            match ClipmapPlan::plan_with_deferred_levels(&loaded.node, clipmap, capacity, deferred)
            {
                Ok(plan) => break plan,
                Err(_) if levels > 1 && extra_levels == 0 => levels -= 1,
                Err(error) => return Err(format!("clipmap plan: {error}")),
            }
        };
        let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;

        let normals = if self.normals.atlas_bytes(atlas_side) <= limits.max_buffer_size {
            self.normals
        } else {
            ClipmapNormalSource::Field
        };
        let render_config = ClipmapRenderConfig {
            width,
            height,
            atlas_side,
            step_scale: 1.0 / lipschitz as f32,
            normals,
        };

        let hit_materials =
            sculpt && input::query_param("sculpt_material").as_deref() != Some("baked");
        let material_sampling = if hit_materials {
            ClipmapMaterialSampling::Hit
        } else if sculpt {
            ClipmapMaterialSampling::Geometry
        } else {
            ClipmapMaterialSampling::Reduced
        };
        let tolerance_px = if sculpt {
            input::query_param("lod_error_px").and_then(|value| value.parse::<f64>().ok())
        } else {
            None
        };
        let renderer = ClipmapRenderer::new_baked_list_with_refinement(
            &self.gpu.device,
            &self.gpu.queue,
            &loaded.list,
            plan,
            render_config,
            streaming.then_some(&sdf_platform_web::WEB),
            material_sampling,
            tolerance_px,
        )?;
        let mut renderer = if input::query_param("camera_fill").as_deref() == Some("0") {
            renderer
        } else {
            renderer.with_camera_fill()
        };
        renderer.set_plan_ms(plan_ms);
        renderer.set_plan_timing(
            self.perf.is_some()
                && input::query_param("perf_plan_breakdown").as_deref() == Some("1"),
        );
        if Perf::gpu_requested() {
            renderer.enable_gpu_pass_timing();
            set_global(
                "__sdfGpuTiming",
                &JsValue::from_bool(renderer.gpu_timers_enabled()),
            );
        }
        let materials = match scene {
            SceneId::CakeMesh => mesh_csg::cake_mesh_materials(),
            SceneId::MeshCsg(_) => mesh_csg::materials(),
            _ => example_materials(example),
        };
        if !materials.is_empty() {
            renderer.set_materials(materials)?;
        }
        if let Some(revision) = preserved_revision {
            renderer.adopt_built_revision(revision)?;
        }
        renderer.set_shadows(self.shadows);
        self.adaptive_sculpt_edits = false;
        self.sculpt_edit_min_cells = None;
        if sculpt {
            renderer.set_stream_focus(sculpt_focus);
            renderer.set_studio_background(true);
            renderer.set_studio_color(background);
            if input::query_param("perf_incremental").as_deref() != Some("0") {
                renderer.enable_incremental_baking();
            }
            if input::query_param("perf_progressive").as_deref() != Some("0") {
                let edit_override = input::query_param("perf_progressive_cells")
                    .and_then(|value| value.parse::<usize>().ok())
                    .filter(|cells| *cells > 0);
                self.adaptive_sculpt_edits = edit_override.is_none();
                self.sculpt_edit_min_cells = edit_override;
                let deformation_override = input::query_param("perf_progressive_deformation_cells")
                    .and_then(|value| value.parse::<usize>().ok())
                    .filter(|cells| *cells > 0)
                    .or(edit_override);
                let deformation_minimum =
                    deformation_override.unwrap_or(SCULPT_DEFORMATION_PROGRESSIVE_EDIT_MIN_CELLS);
                renderer.set_progressive_edit_min_cells(edit_override);
                renderer.set_progressive_deformation_min_cells(Some(deformation_minimum));
            }
        }
        if let Some(cells) = input::query_param("perf_edit_cells")
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|cells| *cells > 0)
        {
            renderer.set_edit_plan_cells(cells);
        }
        renderer.set_camera_work_budget(Some(
            self.perf
                .as_ref()
                .and_then(|perf| perf.camera_plan_ms)
                .unwrap_or(CAMERA_PLAN_MS),
        ));
        renderer.set_skip_finest_levels(distance_hold as u32);
        if let Some(stream) = renderer.stream_mut() {
            stream.set_distance_held_levels(distance_hold);
            if sculpt {
                stream.set_model_proof_budget(Some(Duration::from_millis(4)));
            }
            stream.set_prefer_small_regional_recenters(stream.clipmap().region_levels() > 1);
            stream.set_prioritize_edit_regions(
                input::query_param("perf_brush_region_priority").as_deref() != Some("0"),
            );
            stream.set_prefer_edits_on_published_stack(
                input::query_param("perf_edit_priority").as_deref() != Some("0"),
            );
        }
        if sculpt && streaming && self.sculpt_volume_enabled {
            renderer.prepare_sculpt_volume();
        }

        // A streaming clipmap owns a revision pipeline; the edit session is
        // its authored base. Static compact builds have no live edit path.
        let previous_edits = self.edit_count();
        self.pending_stamps.clear();
        if !preserve_history {
            self.sculpt_strokes.clear();
            self.sculpt_redo.clear();
            self.session = if streaming {
                Some(EditSession::from_edit_list(loaded.list.clone()))
            } else {
                if self.edit_tool != EditTool::CutPipe {
                    self.edit_tool = EditTool::Off;
                }
                None
            };
        }
        if !sculpt {
            if self.edit_tool.is_deformation() {
                self.edit_tool = EditTool::SmoothCut;
            }
            if self.last_edit_tool.is_deformation() {
                self.last_edit_tool = EditTool::SmoothCut;
            }
        }
        if scene_changed {
            self.project.preview = None;
            self.project.model_mode = false;
        }
        if sculpt && scene_changed {
            self.symmetry = restored_view
                .map(|(_, settings)| settings)
                .unwrap_or_default();
            self.sculpt_picker = SculptPicker::default();
            self.sync_symmetry_ui();
            // The sculpt shelf starts in add mode with a soft, mid-sized brush.
            // Smooth tool variants still fall back to hard ops at 0% smoothness.
            self.edit_tool = EditTool::SmoothAdd;
            self.brush = 0.40;
            self.smoothness = 0.5;
        }
        self.input.borrow_mut().set_sculpt_mode(sculpt);
        self.input.borrow_mut().set_brush_enabled(
            !self.project.model_mode
                && !matches!(self.edit_tool, EditTool::Off | EditTool::CutPipe),
        );
        // Rebuilding from the composed list keeps the geometry but folds the
        // authored suffix into the new base, so undo history cannot span it.
        if !preserve_history {
            self.baked_edits = if scene_changed {
                0
            } else {
                self.baked_edits + previous_edits
            };
        }

        let stats = renderer.stats();
        let normal_label = if stats.normals == self.normals {
            stats.normals.short()
        } else {
            "field (atlas exceeds device buffer limit)"
        };
        let material_note = if hit_materials {
            " · materials at hit".to_string()
        } else if stats.materials {
            format!(
                " · materials {:.0} MiB",
                stats.material_atlas_bytes as f64 / (1024.0 * 1024.0)
            )
        } else {
            String::new()
        };
        self.details = format!(
            "{} levels · {} bricks · atlas {:.1}% · normals {} · plan {:.0} ms · bake {:.0} ms · {:.0} MiB{material_note}",
            stats.levels,
            stats.total_slots,
            stats.occupancy() * 100.0,
            normal_label,
            stats.plan_ms,
            stats.bake_ms,
            stats.persistent_bytes as f64 / (1024.0 * 1024.0),
        );

        let view = renderer.texture_view();
        self.gpu.set_source(view);
        self.sculpt_trace = None;
        self.renderer = Some(renderer);
        self.built = true;
        self.scene_field = Some(loaded.node);
        self.streaming = streaming;
        self.camera_work_pending = sculpt && streaming;
        self.navigation_until = None;
        self.refinement_pacing = PreviewPacing::default();
        self.restart_edit_worker(
            scene,
            model.as_ref().map(|m| m.to_json()),
            generated_base_len,
        );
        self.project.pending_base = None;
        self.project.model = model;
        self.project.background = background;
        self.scene = scene;
        self.hud.sync_scene_selects(scene);
        if sculpt {
            // The modeling workspace opens directly: no Start click, no
            // pointer capture, and the cursor stays a visible brush ring.
            // iOS Safari has no Pointer Lock API at all, so only exit when
            // a lock is actually held (which implies the API exists).
            if let Some(document) = web_sys::window().and_then(|window| window.document()) {
                if document.pointer_lock_element().is_some() {
                    document.exit_pointer_lock();
                }
            }
            self.input.borrow_mut().mark_started();
        }
        if three_uprights {
            let _ = self.canvas.set_attribute("data-three-uprights", "");
        } else {
            let _ = self.canvas.remove_attribute("data-three-uprights");
        }
        self.quality = quality;
        self.bounds = bounds;
        self.fly_speed = world
            .as_ref()
            .map(|world| world.fly_speed)
            .or(cake_world.then_some(CAKE_WORLD_FLY_SPEED))
            .or(three_uprights.then_some(3.5));
        self.build_ms = started.elapsed().as_secs_f64() * 1000.0;

        if scene_changed {
            self.camera = OrbitCamera::default();
            if let Some(player) = self.player.as_mut() {
                *player = PlayerPhysics::default();
            }
            if three_uprights {
                let landing_index = three_uprights::LANDINGS
                    .iter()
                    .position(|landing| self.pose_name.as_deref() == Some(landing.name))
                    .unwrap_or(0);
                self.place_landing(landing_index);
            } else if let Some(pose) = pose {
                self.camera.look_from(pose.eye, pose.target);
            } else {
                self.camera.frame(bounds);
            }
            // The authored scene pose is composed for landscape; through a
            // narrow portrait frustum it crops the subject. On compact/touch
            // viewports frame sculpt scenes instead — the same move as the
            // Frame scene button — unless a pose was explicitly requested.
            // This covers the first build and later scene switches; home
            // follows below so Reset camera keeps the framed view.
            if sculpt && self.pose_name.is_none() {
                if self.input.borrow().compact_controls() {
                    self.camera.frame(bounds);
                    // Keep the default X reflection plane centered in the front view.
                    self.camera.target.x = 0.0;
                    // Give wide sculptures (especially Clay Sphere) horizontal
                    // breathing room on narrow phones, preserving the framed eye.
                    let aspect = f64::from(self.canvas.client_width().max(1))
                        / f64::from(self.canvas.client_height().max(1));
                    let half_width = (bounds.max.x - self.camera.target.x)
                        .max(self.camera.target.x - bounds.min.x);
                    let horizontal_half_fov = (1.1 * half_width / self.camera.distance)
                        .clamp(0.0, 0.99)
                        .asin();
                    self.camera.fov_y = self
                        .camera
                        .fov_y
                        .max(2.0 * (horizontal_half_fov.tan() / aspect).atan());
                } else {
                    // Give the floating dock a margin while preserving the authored
                    // opening eye and the surface-focused streaming origin.
                    self.camera.fov_y = 2.0 * ((self.camera.fov_y * 0.5).tan() * 1.32).atan();
                }
            }
            self.pose_name = None;
        }
        if !preserve_history {
            self.home = self.camera;
        }
        if let Some((camera, _)) = restored_view {
            self.camera = camera;
        }
        self.lod_focus_picker = SculptPicker::default();
        self.grab_hover = None;
        self.lod_hold = false;
        self.lod_distance_hold = distance_hold as u32;
        self.update_idle_lod(Instant::now(), true);
        if let Some(demo) = &mut self.actors {
            demo.reset(Instant::now());
        }
        if scene_changed {
            self.shooter.clear();
        }
        if scene_changed {
            self.spawn_walking_player();
        }
        self.refresh_cursor();
        self.hud.sync_brush_operation(self.edit_tool);
        self.hud.sync_sculpt_brush(self.edit_tool);
        if self.started {
            self.hud.set_overlay(false, "");
        }
        self.hud
            .landing_controls
            .set_hidden(!self.started || !three_uprights);
        self.status = if streaming {
            "clipmap follows the camera".into()
        } else {
            "static clipmap".into()
        };
        self.update_hud();
        set_global("__sdfBuildMs", &JsValue::from_f64(self.build_ms));
        set_global("__sdfScene", &JsValue::from_str(scene.label()));
        if let (Some(perf), Some(start)) = (&self.perf, perf_start) {
            perf.span(
                "build",
                start,
                perf.now(),
                &[
                    ("planMs", plan_ms),
                    ("detailSlots", stats.detail_slots as f64),
                    ("detailPatches", stats.detail_patches as f64),
                    ("persistentBytes", stats.persistent_bytes as f64),
                ],
            );
        }
        log::info!(
            "built {} at {width}x{height} in {:.0} ms ({} levels, {} slots)",
            scene.label(),
            self.build_ms,
            stats.levels,
            stats.total_slots
        );
        Ok(())
    }

    fn update_hud(&self) {
        self.hud.lod.set_level_view(self.debug == DebugView::Level);
        if let Some(stream) = self
            .renderer
            .as_ref()
            .and_then(ClipmapRenderer::stream)
            .filter(|_| self.is_sculpt())
        {
            let first = self.lod_distance_hold.max(u32::from(self.lod_hold));
            if let Some(level) = stream.clipmap().level(first) {
                let quality = if self.lod_distance_hold > 0 {
                    "Distance gated"
                } else if self.lod_hold {
                    "Interactive"
                } else if stream.deferred_geometric_regions().is_some() {
                    "Adaptive"
                } else {
                    "Full detail"
                };
                let refill = if stream.has_unresolved_regions_excluding_held() {
                    " · refining…"
                } else {
                    ""
                };
                let distance = self
                    .lod_surface_distance
                    .map_or_else(|| "—".into(), |distance| format!("{distance:.2} m"));
                let residents = (0..stream.level_count())
                    .map(|index| format!("L{index}: {}", stream.resident_count(index)))
                    .collect::<Vec<_>>()
                    .join(" · ");
                self.hud.lod.stats.set_inner_text(&format!(
                    "{quality}{refill} · L{first}–L{}\nSurface distance {distance}\nFinest active spacing {:.2} mm\n{} / {} atlas bricks ({:.0}%)\n{residents}\n{:.0} fps · {:.1} ms stream",
                    stream.level_count() - 1,
                    level.brick_size() * 1000.0 / 7.0,
                    stream.atlas_in_use(), stream.atlas_capacity(),
                    100.0 * stream.atlas_in_use() as f64 / stream.atlas_capacity() as f64,
                    1000.0 / self.frame_ms.max(0.1), self.stream_ms,
                ));
            }
        } else {
            self.hud.lod.stats.set_inner_text("Streaming disabled");
        }
        let (width, height) = self.last_output.size;
        let edits = self.total_edits();
        let noun = if edits == 1 { "edit" } else { "edits" };
        let edit_note = if self.baked_edits > 0 {
            format!(" · {edits} {noun} ({} baked)", self.baked_edits)
        } else if edits > 0 {
            format!(" · {edits} {noun}")
        } else {
            String::new()
        };
        self.hud.title.set_inner_text(&format!(
            "{} · {width}×{height}{edit_note}",
            self.scene.label()
        ));
        self.hud.fps.set_inner_text(&format!(
            "{:.0} fps · {:.1} ms · submit {:.1} ms · max {:.0} ms · build {:.0} ms",
            1000.0 / self.frame_ms.max(0.1),
            self.frame_ms,
            self.render_ms,
            self.max_frame_ms,
            self.build_ms
        ));
        let material_bytes = self
            .renderer
            .as_ref()
            .map_or(0, ClipmapRenderer::material_atlas_bytes);
        if material_bytes > 0 && !self.details.contains(" · materials ") {
            self.hud.stats.set_inner_text(&format!(
                "{} · materials {:.0} MiB",
                self.details,
                material_bytes as f64 / (1024.0 * 1024.0)
            ));
        } else {
            self.hud.stats.set_inner_text(&self.details);
        }
        let stream = self.renderer.as_ref().and_then(|renderer| {
            let stream = renderer.stream()?;
            let stats = stream.stats();
            Some(format!(
                "{} recenters · {} edge bricks pending · {} baked",
                stats.updates,
                stream.pending_bricks(),
                stats.baked
            ))
        });
        if let Some(stream) = stream {
            self.hud.stream.set_inner_text(&stream);
        } else {
            self.hud.stream.set_inner_text("static build");
        }
        self.refresh_smooth_toggle();
        self.refresh_pointer_hint();
        self.hud
            .brick_legend
            .set_hidden(self.debug != DebugView::BrickResidency);
        let pipe_mode = self.edit_tool == EditTool::CutPipe;
        let brush_note = if pipe_mode {
            String::new()
        } else {
            format!(" · r {:.2} m", self.brush_radius())
        };
        self.hud.status.set_inner_text(&format!(
            "{} · {} · view: {} · shadows: {} · edit: {}{brush_note}{}",
            self.status,
            if self.player.is_some() {
                "walking"
            } else {
                "flight"
            },
            self.debug.label(),
            if self.shadows { "on" } else { "off" },
            self.edit_tool.label(),
            if self.pointer_locked {
                " · pointer locked"
            } else {
                ""
            }
        ));
        let mode = self.edit_tool.index().to_string();
        if self.hud.edit_mode.value() != mode {
            self.hud.edit_mode.set_value(&mode);
        }
        let brush = format!("{:.2}", self.brush);
        if self.hud.brush.value() != brush {
            self.hud.brush.set_value(&brush);
        }
        let smoothness = (self.smoothness * 100.0).round();
        let smooth = format!("{smoothness:.0}");
        if self.hud.smoothness.value() != smooth {
            self.hud.smoothness.set_value(&smooth);
        }
        self.hud
            .smoothness
            .set_disabled(!self.edit_tool.is_smooth());
        self.sync_material_ui();
        self.hud.brush.set_disabled(pipe_mode);
        self.hud.sync_sculpt_brush(self.edit_tool);
        let size_cm = (self.brush * 100.0).round().clamp(5.0, 80.0);
        let size = format!("{size_cm:.0}");
        let size_text = format!("{:.0} cm", self.brush_radius() * 100.0);
        for range in [&self.hud.sculpt_size, &self.hud.sculpt_m_size] {
            sync_sculpt_range(range, &size);
        }
        for label in [&self.hud.sculpt_size_label, &self.hud.sculpt_m_size_label] {
            let text = &size_text;
            if label.text_content().as_deref() != Some(text) {
                label.set_text_content(Some(text));
            }
        }
        let strength = format!("{:.0}", self.deformation_strength * 100.0);
        for range in [&self.hud.sculpt_strength, &self.hud.sculpt_m_strength] {
            sync_sculpt_range(range, &strength);
        }
        for label in [
            &self.hud.sculpt_strength_label,
            &self.hud.sculpt_m_strength_label,
        ] {
            let text = &format!("{strength}%");
            if label.text_content().as_deref() != Some(text) {
                label.set_text_content(Some(text));
            }
        }
        let csg_strength = format!("{:.0}", self.brush_strength * 100.0);
        for range in [
            &self.hud.sculpt_csg_strength,
            &self.hud.sculpt_m_csg_strength,
        ] {
            sync_sculpt_range(range, &csg_strength);
        }
        for label in [
            &self.hud.sculpt_csg_strength_label,
            &self.hud.sculpt_m_csg_strength_label,
        ] {
            let text = &format!("{csg_strength}%");
            if label.text_content().as_deref() != Some(text) {
                label.set_text_content(Some(text));
            }
        }
        let smooth = format!("{smoothness:.0}");
        for range in [&self.hud.sculpt_smoothness, &self.hud.sculpt_m_smoothness] {
            sync_sculpt_range(range, &smooth);
        }
        for label in [
            &self.hud.sculpt_smooth_label,
            &self.hud.sculpt_m_smooth_label,
        ] {
            let text = &format!("{smoothness:.0}%");
            if label.text_content().as_deref() != Some(text) {
                label.set_text_content(Some(text));
            }
        }
        let undo_available = if self.is_sculpt() {
            self.has_active_deformation() || !self.sculpt_strokes.is_empty()
        } else {
            !self.pending_stamps.is_empty()
                || self
                    .session
                    .as_ref()
                    .is_some_and(|session| session.history_len() > 0)
        };
        self.hud.sculpt_undo.set_disabled(!undo_available);
        self.hud.sculpt_m_undo.set_disabled(!undo_available);
        let redo_available = self.is_sculpt() && !self.sculpt_redo.is_empty();
        self.hud.sculpt_redo.set_disabled(!redo_available);
        self.hud.sculpt_m_redo.set_disabled(!redo_available);
        set_global(
            "__sdfStrokes",
            &JsValue::from_f64(
                (self.sculpt_strokes.len() + usize::from(self.has_active_deformation())) as f64,
            ),
        );
        set_global(
            "__sdfEditMode",
            &JsValue::from_f64(self.edit_tool.index() as f64),
        );
        set_global("__sdfEdits", &JsValue::from_f64(self.total_edits() as f64));
        set_global(
            "__sdfPointerLocked",
            &JsValue::from_bool(self.pointer_locked),
        );
        set_global(
            "__sdfTiming",
            &JsValue::from_str(&format!(
                "interval {:.0} work {:.0} stream {:.0} render {:.0} max {:.0}",
                self.interval_ms, self.render_ms, self.stream_ms, self.render_ms, self.max_frame_ms
            )),
        );
        let camera = self.camera.to_camera();
        set_global(
            "__sdfCamera",
            &JsValue::from_str(&format!(
                "eye {:.2},{:.2},{:.2} target {:.2},{:.2},{:.2}",
                camera.eye.x,
                camera.eye.y,
                camera.eye.z,
                camera.target.x,
                camera.target.y,
                camera.target.z
            )),
        );
    }

    fn fail(&mut self, error: &str) {
        log::error!("{error}");
        self.status = error.to_string();
        self.hud.set_overlay(true, error);
        self.hud.status.set_inner_text(error);
        set_global("__sdfError", &JsValue::from_str(error));
    }
}

fn trace_scene(
    ray: &sdf_core::Ray,
    lipschitz: f64,
    field: impl Fn(Vec3) -> f64,
) -> Option<(f64, Vec3)> {
    let mut t = 0.0;
    for _ in 0..256 {
        let point = ray.at(t);
        // Flight can put the eye inside a solid. Use the distance magnitude
        // there so the ray advances to the first exit surface.
        let distance = field(point).abs();
        if !distance.is_finite() {
            return None;
        }
        if distance < 1e-3 {
            return Some((t, point));
        }
        t += (distance / lipschitz).max(1e-4);
        if t > 5000.0 {
            return None;
        }
    }
    None
}

fn pick_pose<'a>(
    poses: &'a [sdf_core::CameraPose],
    name: Option<&str>,
) -> Option<&'a sdf_core::CameraPose> {
    match name {
        Some(name) => poses
            .iter()
            .find(|pose| pose.name.eq_ignore_ascii_case(name))
            .or_else(|| poses.first()),
        None => poses.first(),
    }
}

fn populate_scene_select(document: &Document, select: &HtmlSelectElement) -> Result<(), JsValue> {
    for (index, entry) in scenes::catalog().iter().enumerate() {
        let option = document
            .create_element("option")?
            .dyn_into::<web_sys::HtmlOptionElement>()?;
        option.set_value(&index.to_string());
        option.set_label(entry.label);
        select.append_child(&option)?;
    }
    Ok(())
}

fn populate_quality_select(document: &Document, select: &HtmlSelectElement) -> Result<(), JsValue> {
    for (index, quality) in QUALITIES.iter().enumerate() {
        let option = document
            .create_element("option")?
            .dyn_into::<web_sys::HtmlOptionElement>()?;
        option.set_value(&index.to_string());
        option.set_label(quality.label);
        select.append_child(&option)?;
    }
    Ok(())
}

fn wire_controls(hud: &Hud, input: &Rc<RefCell<Input>>) {
    hud.lod.wire(input);
    hud.symmetry.wire(input);
    hud.symmetry_mobile.wire(input);
    wire_material_editor(&hud.material_editor, input);
    wire_material_editor(&hud.sculpt_material_editor, input);
    wire_material_editor(&hud.sculpt_m_material_editor, input);
    // Native slider thumbs move immediately; update their filled tracks on the
    // same input event while the periodic HUD sync handles external changes.
    {
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |event: web_sys::Event| {
            if let Some(range) = event
                .target()
                .and_then(|target| target.dyn_into::<HtmlInputElement>().ok())
                .filter(|input| input.type_() == "range")
            {
                sync_sculpt_range(&range, &range.value());
            }
        });
        let _ = hud
            .sculpt_ui
            .add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let select = hud.landing_select.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().landing_request = select.value().parse().ok();
        });
        let _ = hud
            .landing_select
            .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let shoot = hud.tap_shoot.clone();
        let input = Rc::clone(input);
        input.borrow_mut().tap_to_shoot = shoot.checked();
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().tap_to_shoot = shoot.checked();
        });
        let _ = hud
            .tap_mode
            .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let add = hud.brush_add.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().brush_add_request = Some(add.checked());
        });
        let _ = hud
            .brush_operation
            .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let select = &hud.scene_select;
        let source = select.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(index) = source.value().parse::<usize>() {
                input.borrow_mut().scene_request = Some(index);
            }
        });
        let _ = select.add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for select in [&hud.quality_select, &hud.sculpt_m_quality] {
        let source = select.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(index) = source.value().parse::<usize>() {
                input.borrow_mut().quality_request = Some(index);
            }
        });
        let _ = select.add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for checkbox in [&hud.shadows, &hud.sculpt_m_shadows] {
        let source = checkbox.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().shadows_request = Some(source.checked());
        });
        let _ =
            checkbox.add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let select = hud.edit_mode.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(index) = select.value().parse::<u8>() {
                input.borrow_mut().edit_mode_request = Some(index);
            }
        });
        let _ = hud
            .edit_mode
            .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let range = hud.brush.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(radius) = range.value().parse::<f64>() {
                input.borrow_mut().brush_request = Some(radius);
            }
        });
        let _ = hud
            .brush
            .add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let range = hud.smoothness.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(percent) = range.value().parse::<f64>() {
                input.borrow_mut().smoothness_request = Some(percent / 100.0);
            }
        });
        let _ = hud
            .smoothness
            .add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for select in [
        hud.material_select.clone(),
        hud.sculpt_material.clone(),
        hud.sculpt_m_material.clone(),
    ] {
        let source = select.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(index) = source.value().parse::<usize>() {
                input.borrow_mut().material_request = Some(index);
            }
        });
        let _ = select.add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().undo = true;
        });
        let _ = hud
            .undo
            .add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for button in [&hud.reset, &hud.sculpt_m_reset] {
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().reset_camera = true;
        });
        let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for button in [&hud.frame, &hud.sculpt_m_frame] {
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().frame_scene = true;
        });
        let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    // Fullscreen the document rather than the canvas so the floating HTML
    // controls, cursor and symmetry overlay remain in the fullscreen subtree.
    if let Some(document) = hud.canvas.owner_document() {
        for button in [&hud.fullscreen, &hud.sculpt_m_fullscreen] {
            let document = document.clone();
            let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                if document.fullscreen_element().is_some() {
                    document.exit_fullscreen();
                } else if let Some(root) = document.document_element() {
                    let _ = root.request_fullscreen();
                }
            });
            let _ =
                button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
            closure.forget();
        }
        let buttons = [hud.fullscreen.clone(), hud.sculpt_m_fullscreen.clone()];
        let fullscreen_document = document.clone();
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            let active = fullscreen_document.fullscreen_element().is_some();
            for button in &buttons {
                button.set_inner_text(if active {
                    "Exit fullscreen"
                } else {
                    "Fullscreen"
                });
                let _ = button.set_attribute("aria-pressed", if active { "true" } else { "false" });
            }
        });
        let _ = document
            .add_event_listener_with_callback("fullscreenchange", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for (buttons, add) in [
        ([&hud.sculpt_add, &hud.sculpt_m_add], true),
        ([&hud.sculpt_subtract, &hud.sculpt_m_subtract], false),
    ] {
        for button in buttons {
            let input = Rc::clone(input);
            let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                input.borrow_mut().brush_add_request = Some(add);
            });
            let _ =
                button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
            closure.forget();
        }
    }
    for button in [&hud.sculpt_grab, &hud.sculpt_m_grab] {
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().edit_mode_request = Some(EditTool::Grab.index() as u8);
        });
        let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for range in [&hud.sculpt_size, &hud.sculpt_m_size] {
        let source = range.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(centimetres) = source.value().parse::<f64>() {
                input.borrow_mut().brush_request = Some(centimetres / 100.0);
            }
        });
        let _ = range.add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for range in [&hud.sculpt_strength, &hud.sculpt_m_strength] {
        let source = range.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(percent) = source.value().parse::<f64>() {
                input.borrow_mut().deformation_strength_request = Some(percent / 100.0);
            }
        });
        let _ = range.add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for range in [&hud.sculpt_csg_strength, &hud.sculpt_m_csg_strength] {
        let source = range.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(percent) = source.value().parse::<f64>() {
                input.borrow_mut().brush_strength_request = Some(percent / 100.0);
            }
        });
        let _ = range.add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for range in [&hud.sculpt_smoothness, &hud.sculpt_m_smoothness] {
        let source = range.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Ok(percent) = source.value().parse::<f64>() {
                input.borrow_mut().smoothness_request = Some(percent / 100.0);
            }
        });
        let _ = range.add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for button in [&hud.sculpt_undo, &hud.sculpt_m_undo] {
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().undo = true;
        });
        let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    for button in [&hud.sculpt_redo, &hud.sculpt_m_redo] {
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().redo = true;
        });
        let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    // The desktop and touch layouts share the same popout state.
    // The mobile Brush button also supports a quick vertical size adjustment.
    let fold_buttons = [
        (hud.sculpt_fold_brush.clone(), "brush"),
        (hud.sculpt_m_fold_size.clone(), "brush"),
        (hud.sculpt_fold_material.clone(), "material"),
        (hud.sculpt_m_fold_material.clone(), "material"),
        (hud.symmetry.fold.clone(), "symmetry"),
        (hud.symmetry_mobile.fold.clone(), "symmetry"),
        (hud.sculpt_fold_more.clone(), "more"),
        (hud.sculpt_m_fold_more.clone(), "more"),
        (hud.sculpt_fold_help.clone(), "help"),
        (hud.sculpt_m_fold_help.clone(), "help"),
    ];
    for (button, name) in &fold_buttons {
        if button == &hud.sculpt_m_fold_size {
            continue;
        }
        let ui = hud.sculpt_ui.clone();
        let all = fold_buttons.clone();
        let name = *name;
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            toggle_foldout(&ui, &all, name);
        });
        let _ = button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    wire_drag_button(
        &hud.sculpt_ui,
        &hud.sculpt_m_fold_size,
        &hud.sculpt_m_size,
        "brush",
        &fold_buttons,
        DRAG_CM_PER_PX,
        input,
        |input, cm| input.brush_request = Some(cm / 100.0),
    );
    // Keyboard and assistive-technology activation has no pointer sequence.
    {
        let ui = hud.sculpt_ui.clone();
        let all = fold_buttons.clone();
        let closure =
            Closure::<dyn FnMut(web_sys::MouseEvent)>::new(move |event: web_sys::MouseEvent| {
                if event.detail() == 0 {
                    toggle_foldout(&ui, &all, "brush");
                }
            });
        let _ = hud
            .sculpt_m_fold_size
            .add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let ui = hud.sculpt_ui.clone();
        let all = fold_buttons.clone();
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            let _ = ui.remove_attribute("data-foldout");
            for (other, _) in &all {
                let _ = other.set_attribute("aria-expanded", "false");
            }
        });
        let _ = hud
            .canvas
            .add_event_listener_with_callback("pointerdown", closure.as_ref().unchecked_ref());
        closure.forget();
    }
}

/// Vertical drag distance in pixels before a press on a mobile foldout button
/// becomes a value drag rather than a tap.
const DRAG_THRESHOLD_PX: f64 = 6.0;
/// Brush centimetres per pixel of vertical drag on the Size button.
const DRAG_CM_PER_PX: f64 = 0.25;

/// Toggle which foldout panel is open (none when `fold` is already
/// open) and sync the buttons' aria-expanded state.
fn toggle_foldout(ui: &HtmlElement, buttons: &[(HtmlButtonElement, &'static str)], fold: &str) {
    let current = ui.get_attribute("data-foldout").unwrap_or_default();
    let next = if current == fold { "" } else { fold };
    if next.is_empty() {
        let _ = ui.remove_attribute("data-foldout");
    } else {
        let _ = ui.set_attribute("data-foldout", next);
    }
    for (button, name) in buttons {
        let expanded = if *name == next { "true" } else { "false" };
        let _ = button.set_attribute("aria-expanded", expanded);
    }
}

struct DragState {
    pointer: i32,
    start_y: f64,
    start_value: f64,
    min: f64,
    max: f64,
    step: f64,
    dragging: bool,
}

/// Wire a mobile foldout button as a vertical drag control: press and drag up
/// to increase the value (like dragging the panel slider's thumb), tap without
/// dragging to toggle the foldout panel. The current value, range and step are
/// read from the paired slider, which the per-frame sync keeps current, and
/// changes go out through the same request flags the slider uses.
fn wire_drag_button(
    ui: &HtmlElement,
    button: &HtmlButtonElement,
    slider: &HtmlInputElement,
    fold: &'static str,
    fold_buttons: &[(HtmlButtonElement, &'static str)],
    units_per_px: f64,
    input: &Rc<RefCell<Input>>,
    apply: impl Fn(&mut Input, f64) + 'static,
) {
    let apply = Rc::new(apply);
    let state = Rc::new(RefCell::new(None::<DragState>));

    {
        let state = Rc::clone(&state);
        let slider = slider.clone();
        let captured = button.clone();
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<web_sys::PointerEvent>() else {
                return;
            };
            if pointer.button() != 0 {
                return;
            }
            let number = |text: String, fallback: f64| text.parse::<f64>().unwrap_or(fallback);
            *state.borrow_mut() = Some(DragState {
                pointer: pointer.pointer_id(),
                start_y: f64::from(pointer.client_y()),
                start_value: number(slider.value(), 0.0),
                min: number(slider.min(), 0.0),
                max: number(slider.max(), 100.0),
                step: number(slider.step(), 1.0).max(1e-6),
                dragging: false,
            });
            let _ = captured.set_pointer_capture(pointer.pointer_id());
            pointer.prevent_default();
        });
        let _ = button
            .add_event_listener_with_callback("pointerdown", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let state = Rc::clone(&state);
        let input = Rc::clone(input);
        let apply = Rc::clone(&apply);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<web_sys::PointerEvent>() else {
                return;
            };
            let mut guard = state.borrow_mut();
            let Some(drag) = guard.as_mut() else {
                return;
            };
            if pointer.pointer_id() != drag.pointer {
                return;
            }
            let dy = drag.start_y - f64::from(pointer.client_y());
            if !drag.dragging {
                if dy.abs() < DRAG_THRESHOLD_PX {
                    return;
                }
                drag.dragging = true;
            }
            let raw = drag.start_value + dy * units_per_px;
            let value = ((raw / drag.step).round() * drag.step).clamp(drag.min, drag.max);
            apply(&mut input.borrow_mut(), value);
            pointer.prevent_default();
        });
        let _ = button
            .add_event_listener_with_callback("pointermove", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let state = Rc::clone(&state);
        let ui = ui.clone();
        let all = fold_buttons.to_vec();
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<web_sys::PointerEvent>() else {
                return;
            };
            let dragging = {
                let guard = state.borrow();
                match guard.as_ref() {
                    Some(drag) if drag.pointer == pointer.pointer_id() => drag.dragging,
                    _ => return,
                }
            };
            let _ = state.borrow_mut().take();
            if !dragging {
                toggle_foldout(&ui, &all, fold);
            }
        });
        let _ =
            button.add_event_listener_with_callback("pointerup", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    {
        let state = Rc::clone(&state);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            let _ = state.borrow_mut().take();
        });
        let _ = button
            .add_event_listener_with_callback("pointercancel", closure.as_ref().unchecked_ref());
        closure.forget();
    }
}

/// Keep programmatic updates and native slider input in sync with the filled track.
fn sync_sculpt_range(range: &HtmlInputElement, value: &str) {
    if range.value() != value {
        range.set_value(value);
    }
    let min = range.min().parse::<f64>().unwrap_or(0.0);
    let max = range.max().parse::<f64>().unwrap_or(100.0);
    let fill = format!(
        "{:.1}%",
        (range.value_as_number() - min) / (max - min) * 100.0
    );
    let style = range.style();
    if style.get_property_value("--range-fill").ok().as_deref() != Some(&fill) {
        let _ = style.set_property("--range-fill", &fill);
    }
}

struct MaterialEditorControls {
    color: HtmlInputElement,
    metalness: HtmlInputElement,
    roughness: HtmlInputElement,
}

impl MaterialEditorControls {
    fn new(document: &Document, prefix: &str) -> Result<Self, JsValue> {
        Ok(Self {
            color: element(document, &format!("{prefix}-color"))?,
            metalness: element(document, &format!("{prefix}-metalness"))?,
            roughness: element(document, &format!("{prefix}-roughness"))?,
        })
    }

    fn sync(&self, material: Material) {
        let colour = colour_hex(material.albedo);
        if self.color.value() != colour {
            self.color.set_value(&colour);
        }
        let metalness = format!("{:.0}", (f64::from(material.metalness) * 100.0).round());
        sync_sculpt_range(&self.metalness, &metalness);
        let roughness = format!("{:.0}", (f64::from(material.roughness) * 100.0).round());
        sync_sculpt_range(&self.roughness, &roughness);
    }
}

struct Hud {
    lod: lod::Controls,
    symmetry: symmetry::Controls,
    symmetry_mobile: symmetry::Controls,
    symmetry_overlay: symmetry::Overlay,
    title: HtmlElement,
    fps: HtmlElement,
    stats: HtmlElement,
    stream: HtmlElement,
    status: HtmlElement,
    overlay: HtmlElement,
    overlay_text: HtmlElement,
    spinner: HtmlElement,
    start_button: HtmlElement,
    tap_mode: HtmlElement,
    tap_shoot: HtmlInputElement,
    brush_operation: HtmlElement,
    brush_add: HtmlInputElement,
    brush_subtract: HtmlInputElement,
    viewer_ui: HtmlElement,
    sculpt_ui: HtmlElement,
    sculpt_add: HtmlButtonElement,
    sculpt_subtract: HtmlButtonElement,
    sculpt_grab: HtmlButtonElement,
    sculpt_size: HtmlInputElement,
    sculpt_strength: HtmlInputElement,
    sculpt_csg_strength: HtmlInputElement,
    sculpt_smoothness: HtmlInputElement,
    sculpt_material: HtmlSelectElement,
    sculpt_subtitle: HtmlElement,
    sculpt_swatch: HtmlElement,
    sculpt_undo: HtmlButtonElement,
    sculpt_redo: HtmlButtonElement,
    // Mobile chrome (compact/touch viewports): duplicates of the sculpt
    // controls above, wired to the same input state.
    sculpt_m_add: HtmlButtonElement,
    sculpt_m_subtract: HtmlButtonElement,
    sculpt_m_grab: HtmlButtonElement,
    sculpt_m_undo: HtmlButtonElement,
    sculpt_m_redo: HtmlButtonElement,
    sculpt_fold_brush: HtmlButtonElement,
    sculpt_fold_material: HtmlButtonElement,
    sculpt_fold_more: HtmlButtonElement,
    sculpt_fold_help: HtmlButtonElement,
    sculpt_m_fold_help: HtmlButtonElement,
    sculpt_m_fold_material: HtmlButtonElement,
    sculpt_m_fold_size: HtmlButtonElement,
    sculpt_m_fold_more: HtmlButtonElement,
    sculpt_m_swatch: HtmlElement,
    sculpt_m_subtitle: HtmlElement,
    sculpt_size_label: HtmlElement,
    sculpt_strength_label: HtmlElement,
    sculpt_csg_strength_label: HtmlElement,
    sculpt_smooth_label: HtmlElement,
    sculpt_m_size_label: HtmlElement,
    sculpt_m_smooth_label: HtmlElement,
    sculpt_m_strength_label: HtmlElement,
    sculpt_m_csg_strength_label: HtmlElement,
    sculpt_m_size: HtmlInputElement,
    sculpt_m_smoothness: HtmlInputElement,
    sculpt_m_strength: HtmlInputElement,
    sculpt_m_csg_strength: HtmlInputElement,
    sculpt_m_material: HtmlSelectElement,
    sculpt_m_material_editor: MaterialEditorControls,
    sculpt_m_quality: HtmlSelectElement,
    sculpt_m_shadows: HtmlInputElement,
    sculpt_m_reset: HtmlElement,
    sculpt_m_frame: HtmlElement,
    sculpt_m_fullscreen: HtmlElement,
    brush_cursor: HtmlElement,
    adapter: Option<HtmlElement>,
    scene_select: HtmlSelectElement,
    landing_controls: HtmlElement,
    landing_select: HtmlSelectElement,
    quality_select: HtmlSelectElement,
    shadows: HtmlInputElement,
    edit_mode: HtmlSelectElement,
    brush: HtmlInputElement,
    smoothness: HtmlInputElement,
    material_select: HtmlSelectElement,
    material_editor: MaterialEditorControls,
    sculpt_material_editor: MaterialEditorControls,
    smooth_toggle: HtmlElement,
    brick_legend: HtmlElement,
    pointer_free: HtmlElement,
    pointer_captured: HtmlElement,
    undo: HtmlElement,
    reset: HtmlElement,
    frame: HtmlElement,
    fullscreen: HtmlElement,
    canvas: HtmlCanvasElement,
}

impl Hud {
    fn new(document: &Document) -> Result<Self, JsValue> {
        Ok(Self {
            lod: lod::Controls::new(document)?,
            symmetry: symmetry::Controls::new(document, "sculpt")?,
            symmetry_mobile: symmetry::Controls::new(document, "sculpt-m")?,
            symmetry_overlay: symmetry::Overlay::new(document)?,
            title: element(document, "hud-title")?,
            fps: element(document, "hud-fps")?,
            stats: element(document, "hud-stats")?,
            stream: element(document, "hud-stream")?,
            status: element(document, "hud-status")?,
            overlay: element(document, "overlay")?,
            overlay_text: element(document, "overlay-text")?,
            spinner: element(document, "spinner")?,
            start_button: element(document, "start")?,
            tap_mode: element(document, "tap-mode")?,
            tap_shoot: element(document, "tap-shoot")?,
            brush_operation: element(document, "brush-operation")?,
            brush_add: element(document, "brush-add")?,
            brush_subtract: element(document, "brush-subtract")?,
            viewer_ui: element(document, "viewer-ui")?,
            sculpt_ui: element(document, "sculpt-ui")?,
            sculpt_add: element(document, "sculpt-add")?,
            sculpt_subtract: element(document, "sculpt-subtract")?,
            sculpt_grab: element(document, "sculpt-grab")?,
            sculpt_size: element(document, "sculpt-size")?,
            sculpt_strength: element(document, "sculpt-strength")?,
            sculpt_csg_strength: element(document, "sculpt-csg-strength")?,
            sculpt_smoothness: element(document, "sculpt-smoothness")?,
            sculpt_material: element(document, "sculpt-material")?,
            sculpt_subtitle: element(document, "sculpt-subtitle")?,
            sculpt_swatch: element(document, "sculpt-swatch")?,
            sculpt_undo: element(document, "sculpt-undo")?,
            sculpt_redo: element(document, "sculpt-redo")?,
            sculpt_m_add: element(document, "sculpt-m-add")?,
            sculpt_m_subtract: element(document, "sculpt-m-subtract")?,
            sculpt_m_grab: element(document, "sculpt-m-grab")?,
            sculpt_m_undo: element(document, "sculpt-m-undo")?,
            sculpt_m_redo: element(document, "sculpt-m-redo")?,
            sculpt_fold_brush: element(document, "sculpt-fold-brush")?,
            sculpt_fold_material: element(document, "sculpt-fold-material")?,
            sculpt_fold_more: element(document, "sculpt-fold-more")?,
            sculpt_fold_help: element(document, "sculpt-fold-help")?,
            sculpt_m_fold_help: element(document, "sculpt-m-fold-help")?,
            sculpt_m_fold_material: element(document, "sculpt-m-fold-material")?,
            sculpt_m_fold_size: element(document, "sculpt-m-fold-size")?,
            sculpt_m_fold_more: element(document, "sculpt-m-fold-more")?,
            sculpt_m_swatch: element(document, "sculpt-m-swatch")?,
            sculpt_m_subtitle: element(document, "sculpt-m-subtitle")?,
            sculpt_size_label: element(document, "sculpt-size-value")?,
            sculpt_strength_label: element(document, "sculpt-strength-value")?,
            sculpt_csg_strength_label: element(document, "sculpt-csg-strength-value")?,
            sculpt_smooth_label: element(document, "sculpt-smoothness-value")?,
            sculpt_m_size_label: element(document, "sculpt-m-size-label")?,
            sculpt_m_smooth_label: element(document, "sculpt-m-smooth-label")?,
            sculpt_m_strength_label: element(document, "sculpt-m-strength-label")?,
            sculpt_m_csg_strength_label: element(document, "sculpt-m-csg-strength-label")?,
            sculpt_m_size: element(document, "sculpt-m-size")?,
            sculpt_m_smoothness: element(document, "sculpt-m-smoothness")?,
            sculpt_m_strength: element(document, "sculpt-m-strength")?,
            sculpt_m_csg_strength: element(document, "sculpt-m-csg-strength")?,
            sculpt_m_material: element(document, "sculpt-m-material")?,
            sculpt_m_material_editor: MaterialEditorControls::new(document, "sculpt-m-material")?,
            sculpt_m_quality: element(document, "sculpt-m-quality")?,
            sculpt_m_shadows: element(document, "sculpt-m-shadows")?,
            sculpt_m_reset: element(document, "sculpt-m-reset")?,
            sculpt_m_frame: element(document, "sculpt-m-frame")?,
            sculpt_m_fullscreen: element(document, "sculpt-m-fullscreen")?,
            brush_cursor: element(document, "brush-cursor")?,
            adapter: document
                .get_element_by_id("adapter")
                .map(|el| el.unchecked_into()),
            scene_select: element(document, "scene")?,
            landing_controls: element(document, "landings")?,
            landing_select: element(document, "landing")?,
            quality_select: element(document, "quality")?,
            shadows: element(document, "shadows")?,
            edit_mode: element(document, "edit-mode")?,
            brush: element(document, "brush")?,
            smoothness: element(document, "smoothness")?,
            material_select: element(document, "material-mode")?,
            material_editor: MaterialEditorControls::new(document, "material")?,
            sculpt_material_editor: MaterialEditorControls::new(document, "sculpt-material")?,
            smooth_toggle: element(document, "smooth-toggle-text")?,
            brick_legend: element(document, "brick-legend")?,
            pointer_free: element(document, "pointer-free")?,
            pointer_captured: element(document, "pointer-captured")?,
            undo: element(document, "undo")?,
            reset: element(document, "reset")?,
            frame: element(document, "frame")?,
            fullscreen: element(document, "fullscreen")?,
            canvas: element(document, "view")?,
        })
    }

    fn sync_scene_selects(&self, scene: SceneId) {
        let index = scene.index().to_string();
        self.scene_select.set_value(&index);
    }

    /// Update the sculpt shelf's header chrome for the selected material.
    fn sync_sculpt_material(&self, preset: usize, custom: &Material, tool: EditTool) {
        let (subtitle, albedo) = if tool.is_deformation() {
            ("Move existing surface".to_string(), None)
        } else if preset == 0 {
            ("Inherit surface".to_string(), None)
        } else if preset == MATERIAL_CUSTOM {
            ("Custom brush".to_string(), Some(custom.albedo))
        } else {
            match sdf_core::EDITOR_MATERIAL_PRESETS.get(preset - 1) {
                Some((label, material)) => (format!("{label} brush"), Some(material.albedo)),
                None => ("Inherit surface".to_string(), None),
            }
        };
        self.sculpt_subtitle.set_inner_text(&subtitle);
        self.sculpt_m_subtitle.set_inner_text(&subtitle);
        let background = albedo.map(|[r, g, b]| {
            let lift = |channel: u8| -> u8 {
                (f64::from(channel) + (255.0 - f64::from(channel)) * 0.38).round() as u8
            };
            let edge = |channel: u8| -> u8 { (f64::from(channel) * 0.62).round() as u8 };
            format!(
                "radial-gradient(circle at 34% 28%, rgb({},{},{}), rgb({},{},{}) 57%, rgb({},{},{}))",
                lift(r),
                lift(g),
                lift(b),
                r,
                g,
                b,
                edge(r),
                edge(g),
                edge(b),
            )
        });
        for swatch in [&self.sculpt_swatch, &self.sculpt_m_swatch] {
            match &background {
                Some(background) => {
                    swatch.style().set_property("background", background).ok();
                }
                None => {
                    swatch.style().remove_property("background").ok();
                }
            }
        }
    }

    fn sync_sculpt_brush(&self, tool: EditTool) {
        let adds = tool.adds_material();
        for button in [&self.sculpt_add, &self.sculpt_m_add] {
            let _ = button.set_attribute(
                "aria-pressed",
                if adds == Some(true) { "true" } else { "false" },
            );
        }
        for button in [&self.sculpt_subtract, &self.sculpt_m_subtract] {
            let _ = button.set_attribute(
                "aria-pressed",
                if adds == Some(false) { "true" } else { "false" },
            );
        }
        for button in [&self.sculpt_grab, &self.sculpt_m_grab] {
            let _ = button.set_attribute(
                "aria-pressed",
                if tool == EditTool::Grab {
                    "true"
                } else {
                    "false"
                },
            );
        }
        let _ = self
            .sculpt_ui
            .toggle_attribute_with_force("data-deformation", tool.is_deformation());
        // Material only applies to additive dabs; subtract mode hides its UI.
        let _ = self
            .sculpt_ui
            .toggle_attribute_with_force("data-subtract", tool.adds_material() == Some(false));
        if adds != Some(true)
            && self.sculpt_ui.get_attribute("data-foldout").as_deref() == Some("material")
        {
            let _ = self.sculpt_ui.remove_attribute("data-foldout");
            for button in [&self.sculpt_fold_material, &self.sculpt_m_fold_material] {
                let _ = button.set_attribute("aria-expanded", "false");
            }
        }
        self.sculpt_smoothness.set_disabled(tool.is_deformation());
        self.sculpt_m_smoothness.set_disabled(tool.is_deformation());
        self.sculpt_csg_strength.set_disabled(tool.is_deformation());
        self.sculpt_m_csg_strength
            .set_disabled(tool.is_deformation());
    }

    fn sync_brush_operation(&self, tool: EditTool) {
        let add = tool.adds_material();
        self.brush_add.set_disabled(add.is_none());
        self.brush_subtract.set_disabled(add.is_none());
        self.brush_add.set_checked(add == Some(true));
        self.brush_subtract.set_checked(add == Some(false));
    }

    fn set_overlay(&self, visible: bool, text: &str) {
        self.overlay
            .style()
            .set_property("display", if visible { "flex" } else { "none" })
            .ok();
        self.overlay_text.set_inner_text(text);
        self.spinner.set_hidden(!visible);
        self.start_button.set_hidden(true);
    }

    fn show_start(&self, message: &str) {
        self.set_overlay(true, message);
        self.spinner.set_hidden(true);
        self.start_button.set_hidden(false);
        let _ = self.start_button.focus();
    }

    fn adapter(&self) -> Option<&HtmlElement> {
        self.adapter.as_ref()
    }
}

fn colour_hex([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn parse_colour(value: &str) -> Option<[u8; 3]> {
    let hex = value.strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    Some([
        u8::from_str_radix(&hex[0..2], 16).ok()?,
        u8::from_str_radix(&hex[2..4], 16).ok()?,
        u8::from_str_radix(&hex[4..6], 16).ok()?,
    ])
}

fn request_material_metalness(input: &mut Input, value: f64) {
    input.material_metalness_request = Some(value);
}

fn request_material_roughness(input: &mut Input, value: f64) {
    input.material_roughness_request = Some(value);
}

fn wire_material_range(
    range: &HtmlInputElement,
    input: &Rc<RefCell<Input>>,
    request: fn(&mut Input, f64),
) {
    let source = range.clone();
    let input = Rc::clone(input);
    let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
        if let Ok(percent) = source.value().parse::<f64>() {
            request(&mut input.borrow_mut(), percent / 100.0);
        }
    });
    let _ = range.add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
    closure.forget();
}

fn wire_material_editor(editor: &MaterialEditorControls, input: &Rc<RefCell<Input>>) {
    {
        let source = editor.color.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            if let Some(colour) = parse_colour(&source.value()) {
                input.borrow_mut().material_color_request = Some(colour);
            }
        });
        let _ = editor
            .color
            .add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
    wire_material_range(&editor.metalness, input, request_material_metalness);
    wire_material_range(&editor.roughness, input, request_material_roughness);
}

fn element<T: JsCast>(document: &Document, id: &str) -> Result<T, JsValue> {
    document
        .get_element_by_id(id)
        .ok_or_else(|| JsValue::from_str(&format!("missing #{id}")))?
        .dyn_into::<T>()
        .map_err(|_| JsValue::from_str(&format!("#{id} has the wrong element type")))
}

type FrameSlot = Rc<RefCell<Option<Closure<dyn FnMut()>>>>;

/// A timer-driven frame loop.
///
/// `requestAnimationFrame` is the usual choice, but headless Chrome (needed for
/// screenshots in CI) does not reliably drive it for a WebGPU canvas. Schedule
/// the next callback after this one finishes to yield to the browser.
fn start_loop(state: Rc<RefCell<App>>) {
    let fixed_delay = state.borrow().perf.as_ref().and_then(|perf| perf.tick_ms);
    let initial_delay = fixed_delay.unwrap_or(FRAME_DELAY_MS);
    let scheduled_delay = Rc::new(Cell::new(initial_delay));
    let timer = Rc::new(Cell::new(None));
    let frame_slot: FrameSlot = Rc::new(RefCell::new(None));
    // On the first sample in an input batch, bring the pending timer forward
    // instead of waiting up to another 16 ms. Never run WebGPU on the input
    // handler's stack or schedule a second loop. Respect fixed-rate profiles.
    if fixed_delay.is_none() && state.borrow().live_dabs {
        let app = Rc::downgrade(&state);
        let slot = Rc::clone(&frame_slot);
        let handle = Rc::clone(&timer);
        let delay = Rc::clone(&scheduled_delay);
        state.borrow().input.borrow_mut().wake_brush = Some(Box::new(move || {
            let Some(app) = app.upgrade() else {
                return;
            };
            let Ok(app) = app.try_borrow() else {
                return;
            };
            if app.edit_tool.is_deformation()
                || !app.gpu.can_present()
                || (app.sculpt_dabs.is_some() && !app.live_dab_stroke())
            {
                return;
            }
            if let (Some(id), Some(window)) = (handle.get(), web_sys::window()) {
                if let Some(next) = schedule(&slot, 0) {
                    window.clear_timeout_with_handle(id);
                    handle.set(Some(next));
                    delay.set(0);
                }
            }
        }));
    }
    let pending_timer = Rc::clone(&timer);
    let loop_slot = Rc::clone(&frame_slot);
    *frame_slot.borrow_mut() = Some(Closure::wrap(Box::new(move || {
        pending_timer.set(None);
        let mut background_deadline = None;
        let mut next_delay = initial_delay;
        let keep_going = match state.try_borrow_mut() {
            Ok(mut app) => {
                let prior_frame = app.frame_count;
                let profile = app.perf.as_ref().map(Perf::now);
                let keep_going = app.frame();
                let frame = app.frame_count;
                if let (Some(perf), Some(start)) = (&mut app.perf, profile) {
                    perf.frame(start, frame, frame > prior_frame, scheduled_delay.get());
                }
                let adaptive_delay = app.next_preview_delay(frame > prior_frame);
                next_delay = fixed_delay.unwrap_or(adaptive_delay);
                app.next_frame_at = (keep_going && frame > prior_frame)
                    .then(|| Instant::now() + Duration::from_millis(next_delay as u64));
                if app.can_schedule_background_stream() {
                    background_deadline = app.next_frame_at;
                }
                keep_going
            }
            Err(_) => true,
        };
        if keep_going {
            scheduled_delay.set(next_delay);
            pending_timer.set(schedule(&loop_slot, next_delay));
            if let (Some(next_frame_at), Some(window)) = (background_deadline, web_sys::window()) {
                let state = Rc::clone(&state);
                let callback = Closure::once_into_js(move || {
                    if let Ok(mut app) = state.try_borrow_mut() {
                        // The original deadline rejects a callback delayed
                        // until a later render.
                        app.run_background_stream(next_frame_at);
                    }
                });
                let _ = window.set_timeout_with_callback_and_timeout_and_arguments_0(
                    callback.unchecked_ref(),
                    0,
                );
            }
        }
    }) as Box<dyn FnMut()>));
    timer.set(schedule(&frame_slot, initial_delay));
    // The loop owns itself for the lifetime of the page.
    std::mem::forget(frame_slot);
}

fn schedule(slot: &FrameSlot, delay_ms: i32) -> Option<i32> {
    let slot = slot.borrow();
    web_sys::window()?
        .set_timeout_with_callback_and_timeout_and_arguments_0(
            slot.as_ref()?.as_ref().unchecked_ref(),
            delay_ms,
        )
        .ok()
}

fn set_global(key: &str, value: &JsValue) {
    if let Some(window) = web_sys::window() {
        let _ = js_sys::Reflect::set(&window, &JsValue::from_str(key), value);
    }
}

/// Resolve after the browser has had a chance to paint the current DOM.
///
/// A macrotask (timer) rather than a microtask: paint happens between tasks.
async fn next_frame() {
    let Some(window) = web_sys::window() else {
        return;
    };
    let promise = js_sys::Promise::new(&mut |resolve, _reject| {
        let callback = Closure::once_into_js(move || {
            let _ = resolve.call0(&JsValue::NULL);
        });
        let _ = window
            .set_timeout_with_callback_and_timeout_and_arguments_0(callback.unchecked_ref(), 0);
    });
    let _ = JsFuture::from(promise).await;
}
