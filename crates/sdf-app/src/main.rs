//! Interactive SDF viewer: load a scene, orbit/fly the camera, and feel the
//! renderer's frame time on the three GPU backends (teacher, brickmap, dense).
//! The viewer starts on the brickmap in lossy (field-only) mode.
//!
//! Controls
//! --------
//! - Left drag: orbit · right/middle drag (or Shift+left): pan · Wheel/pinch: zoom
//! - F: first person (pointer hidden and locked; move the mouse to look) · G: frame
//!   the scene · R: reset the camera · Space: pause rendering
//! - W/A/S/D: fly forward/left/back/right · Q/E: down/up · Shift: 4× speed
//! - T: toggle edit mode · X: switch the brush between add and cut · K: cut pipe
//! - N: start/stop the continuous-animation demo
//! - M: toggle brickmap exact/lossy mode (no rebake)
//! - P: toggle the performance panel · O: save a UI snapshot
//! - B: rebuild · Z: undo edit · Esc: leave first person, or quit
//!
//! `O` saves the egui frame for documentation. It is NOT a verification capture:
//! verification renders raw scene/G-buffer output with no UI, via `sdf-cli` /
//! `sdf-gpu`'s harness, never this path.

mod animation;
mod camera;
mod frame_trace;
mod renderer;
mod scenes;

use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use animation::AnimationDemo;
use camera::{Movement, OrbitCamera};
use egui_wgpu::ScreenDescriptor;
use frame_trace::{EditEvent, EditTrace, FrameTrace, RenderedImage, ViewerTrace};
use renderer::{Backend, BuildRequest, OutputSize, Renderer};
use scenes::{SceneEntry, SceneId};
use sdf_core::animation_workload::AnimationScenario;
use sdf_core::brickmap::BRICK_GRID;
use sdf_core::examples::{
    CAKE_WORLD_CLIPMAP_EXTENT, CAKE_WORLD_FLY_SPEED, CAKE_WORLD_NAME,
    CAKE_WORLD_STREAM_BASE_EXTENT, CAKE_WORLD_STREAM_LEVELS, example_materials, example_pose,
    example_walk_pose,
};
use sdf_core::player::{CutPipe, PlayerPhysics};
use sdf_core::revision::EditSession;
use sdf_core::{BrickmapDomain, EditOp, Node, Preset, RenderSettings, Tape, Vec3};
use sdf_gpu::{BrickmapRenderMode, DebugView};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

const DENSE_GRIDS: [u32; 4] = [64, 128, 256, 384];

/// What a click in the viewport does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditTool {
    Off,
    /// Add a sphere where the click ray hits a surface.
    Union,
    /// Cut a sphere out of the surface under the click.
    Difference,
    SmoothUnion,
    SmoothSubtract,
    CutPipe,
}

impl EditTool {
    const ALL: [Self; 6] = [
        Self::Off,
        Self::Union,
        Self::Difference,
        Self::SmoothUnion,
        Self::SmoothSubtract,
        Self::CutPipe,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Union => "Add sphere",
            Self::Difference => "Cut sphere",
            Self::SmoothUnion => "Smooth union",
            Self::SmoothSubtract => "Smooth subtract",
            Self::CutPipe => "Cut pipe",
        }
    }

    fn op(self, blend: f64) -> Option<EditOp> {
        Some(match self {
            Self::Off | Self::CutPipe => return None,
            Self::SmoothUnion if blend > 0.0 => EditOp::SmoothUnion { k: blend },
            Self::SmoothSubtract if blend > 0.0 => EditOp::SmoothSubtract { k: blend },
            Self::Union | Self::SmoothUnion => EditOp::Union,
            Self::Difference | Self::SmoothSubtract => EditOp::Subtract,
        })
    }

    /// Toggle editing on or off; turning it back on restores `last`.
    fn toggled(self, last: Self) -> Self {
        if self == Self::Off { last } else { Self::Off }
    }

    /// Switch between adding and cutting within the current brush pair.
    fn swapped(self) -> Self {
        match self {
            Self::Difference => Self::Union,
            Self::SmoothUnion => Self::SmoothSubtract,
            Self::SmoothSubtract => Self::SmoothUnion,
            Self::Off | Self::Union | Self::CutPipe => Self::Difference,
        }
    }
}

fn brush_stamp_name(op: EditOp) -> &'static str {
    match op {
        EditOp::SmoothUnion { .. } => "smooth union",
        EditOp::SmoothSubtract { .. } => "smooth subtract",
        EditOp::Subtract => "cut",
        _ => "add",
    }
}

/// A brush placement kept for the HUD.
#[derive(Clone, Copy, Debug)]
struct LastEdit {
    op: EditOp,
    centre: Vec3,
    radius: f64,
}

/// Height the world crop is centred on. All `large_world_2km` geometry lives in
/// roughly y in [-60, 60] (ground slab, hills, towers), so centring the crop on
/// the camera's height would drop the ground out of the box whenever the camera
/// flies high.
const WORLD_SURFACE_Y: f64 = 0.0;
const HISTORY_LEN: usize = 120;
const SPRAY_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 30);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App::default();
    event_loop.run_app(&mut app)?;
    Ok(())
}

#[derive(Default)]
struct App {
    state: Option<State>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title("SDF viewer")
            .with_inner_size(LogicalSize::new(1280.0, 800.0));
        let window = match event_loop.create_window(attributes) {
            Ok(window) => {
                window.focus_window();
                Arc::new(window)
            }
            Err(e) => {
                eprintln!("failed to create window: {e}");
                event_loop.exit();
                return;
            }
        };
        match State::new(window) {
            Ok(state) => self.state = Some(state),
            Err(e) => {
                eprintln!("failed to initialize: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        if matches!(&event, WindowEvent::CloseRequested) {
            event_loop.exit();
            return;
        }

        // A grabbed pointer must be released when another window takes focus,
        // or the cursor stays locked outside the viewer.
        if let WindowEvent::Focused(focused) = &event {
            if *focused {
                state.has_been_focused = true;
            } else {
                state.next_spray = None;
                if state.has_been_focused && state.mouse_look {
                    state.set_first_person(false);
                }
            }
        }

        if let Some(code) = pressed_key(&event) {
            match code {
                KeyCode::Escape => {
                    if state.first_person {
                        // Esc is the reliable way out of a hidden-cursor mode.
                        state.set_first_person(false);
                    } else {
                        event_loop.exit();
                    }
                    return;
                }
                KeyCode::Space => {
                    if state.player.is_some() {
                        state.jump_requested = true;
                    } else {
                        state.live = !state.live;
                        state.render_needed = true;
                    }
                    state.window.request_redraw();
                    return;
                }
                KeyCode::KeyC if state.egui_state.egui_input().modifiers.is_none() => {
                    state.set_walking(state.player.is_none());
                    return;
                }
                KeyCode::KeyF => {
                    state.set_first_person(!state.first_person);
                    return;
                }
                KeyCode::KeyG => {
                    state.frame_scene();
                    return;
                }
                KeyCode::KeyR => {
                    state.reset_camera();
                    state.window.request_redraw();
                    return;
                }
                KeyCode::KeyP => {
                    state.show_perf = !state.show_perf;
                    state.window.request_redraw();
                    return;
                }
                KeyCode::KeyO => {
                    state.capture_requested = true;
                    state.window.request_redraw();
                    return;
                }
                KeyCode::KeyT => {
                    state.toggle_edit_tool();
                    return;
                }
                KeyCode::KeyX => {
                    state.swap_edit_tool();
                    return;
                }
                KeyCode::KeyK if state.egui_state.egui_input().modifiers.is_none() => {
                    let tool = if state.tool == EditTool::CutPipe {
                        state.tool_before_cut_pipe
                    } else {
                        EditTool::CutPipe
                    };
                    state.set_edit_tool(tool);
                    return;
                }
                KeyCode::KeyM => {
                    state.toggle_brickmap_mode();
                    return;
                }
                KeyCode::KeyB => {
                    state.needs_rebuild = true;
                    state.window.request_redraw();
                    return;
                }
                KeyCode::KeyZ => {
                    state.undo_edit();
                    return;
                }
                KeyCode::KeyN => {
                    state.toggle_animation();
                    return;
                }
                _ => {}
            }
        }

        let response = state
            .egui_state
            .on_window_event(state.window.as_ref(), &event);
        if response.repaint {
            state.window.request_redraw();
        }
        if response.consumed {
            return;
        }

        match event {
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    state.config.width = size.width;
                    state.config.height = size.height;
                    state.surface.configure(&state.device, &state.config);
                }
            }
            WindowEvent::RedrawRequested => match state.render_frame() {
                Ok(()) => {}
                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                    state.reconfigure();
                    state.window.request_redraw();
                }
                Err(wgpu::SurfaceError::OutOfMemory) => {
                    eprintln!("surface out of memory");
                    event_loop.exit();
                }
                Err(e) => log::error!("surface error: {e:?}"),
            },
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        let DeviceEvent::MouseMotion { delta: (dx, dy) } = event else {
            return;
        };
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if !state.first_person || !state.mouse_look {
            return;
        }
        // Warping/locking the pointer generates a burst of motion events; drop
        // them so entering first person does not spin the view.
        if Instant::now() < state.look_suppress_until {
            return;
        }
        // The first relative event after the lock reports the cursor's jump,
        // not real mouse movement.
        if state.motion_events_to_ignore > 0 {
            state.motion_events_to_ignore -= 1;
            return;
        }
        state.raw_look.0 += dx;
        state.raw_look.1 += dy;
        state.window.request_redraw();
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(state) = &self.state else {
            return;
        };
        if let Some(limit) = state.exit_after_frames {
            if state.frame_index >= limit {
                let avg = state.average_ms();
                let timing = if state.pipelined {
                    format!("avg render submit {avg:.2} ms")
                } else {
                    let fps = if avg > 0.0 { 1000.0 / avg } else { 0.0 };
                    format!("avg {avg:.2} ms ({fps:.1} fps)")
                };
                println!(
                    "viewer: {} · {} · {} frames in {:?} · {timing} · last {:.2} ms",
                    state.scene_id.label(),
                    state.backend.short(),
                    state.frame_index,
                    state.started.elapsed(),
                    state.last_ms,
                );
                if let Some((stream, pending)) = state
                    .renderer
                    .as_ref()
                    .and_then(|renderer| renderer.clipmap_stream_stats())
                {
                    println!(
                        "stream: {} recenters · {} baked · {} retired · {pending} pending · {} skipped",
                        stream.updates, stream.baked, stream.retired, stream.skipped
                    );
                    if world_pages_enabled() {
                        println!(
                            "world pages: {} restored atlas slots",
                            stream.world_page_reuses
                        );
                    }
                    if stream.static_plan_hits > 0 || stream.static_bake_slots > 0 {
                        println!(
                            "static cache: {} regions · {} resolved cells · {} restored atlas slots",
                            stream.static_plan_hits,
                            stream.static_plan_cells,
                            stream.static_bake_slots
                        );
                    }
                }
                event_loop.exit();
                return;
            }
        }
        // Live mode renders continuously. In on-demand mode the brush also
        // needs to wake up at its next placement, even with no mouse motion.
        event_loop.set_control_flow(if state.live {
            ControlFlow::Poll
        } else if let Some(next) = state.next_spray {
            ControlFlow::WaitUntil(next)
        } else {
            ControlFlow::Wait
        });
        if state.live
            || state.egui_ctx.has_requested_repaint()
            || state.next_spray.is_some_and(|next| Instant::now() >= next)
        {
            state.window.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        // Never leave a first-person session with a locked or hidden cursor.
        if let Some(state) = self.state.as_mut() {
            let _ = state.window.set_cursor_grab(CursorGrabMode::None);
            state.window.set_cursor_visible(true);
            if let Some(trace) = state.trace.as_mut() {
                if let Err(error) = trace.flush() {
                    eprintln!("viewer trace flush failed: {error}");
                }
            }
            if let Some(trace) = state.edit_trace.as_mut() {
                if let Err(error) = trace.flush() {
                    eprintln!("edit trace flush failed: {error}");
                }
            }
            if let Some(log) = state.gpu_span_trace.as_mut() {
                use std::io::Write as _;
                if let Err(error) = log.flush() {
                    eprintln!("GPU span log flush failed: {error}");
                }
            }
        }
    }
}

/// The key code of a non-repeat physical key press, if this event is one.
fn pressed_key(event: &WindowEvent) -> Option<KeyCode> {
    let WindowEvent::KeyboardInput {
        event:
            KeyEvent {
                physical_key: PhysicalKey::Code(code),
                state: ElementState::Pressed,
                repeat: false,
                ..
            },
        ..
    } = event
    else {
        return None;
    };
    Some(*code)
}

struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    catalog: Vec<SceneEntry>,
    scene_id: SceneId,
    scene: Node,
    /// The scene as loaded, before any user edits.
    base_scene: Node,
    /// Ordered, handle-addressed edit state shared by live edits and rebuilds.
    session: EditSession,
    /// Most recent brush placement, for the HUD.
    last_edit: Option<LastEdit>,
    /// The composed scene is stale until `ensure_scene` runs.
    scene_dirty: bool,
    /// `SDF_EDIT_AT` defers the scripted edits to a live frame.
    scripted_edits: Vec<(EditOp, Vec3, f64)>,
    scripted_frame: Option<u64>,
    undo_frame: Option<u64>,
    tool: EditTool,
    /// Last add/cut tool, restored when T turns editing back on.
    last_tool: EditTool,
    tool_before_cut_pipe: EditTool,
    /// Radius of the sphere an edit places, in world units.
    brush: f64,
    /// Blend radius as a percentage of the brush radius.
    brush_smoothness: f64,
    /// Next sphere placement during a primary-button stroke in the viewport.
    next_spray: Option<Instant>,
    tape: Tape,

    camera: OrbitCamera,
    player: Option<PlayerPhysics>,
    jump_requested: bool,
    /// First-person camera: the cursor is hidden and the view turns in place
    /// instead of orbiting around the pivot.
    first_person: bool,
    /// The pointer is grabbed for relative mouse look (first person only).
    mouse_look: bool,
    /// Whether the window has ever been focused; a spurious startup focus-loss
    /// event must not cancel first person.
    has_been_focused: bool,
    /// Raw mouse motion accumulated since the last frame, in points.
    raw_look: (f64, f64),
    /// Ignore raw motion until this time; warping/locking the pointer emits a
    /// burst of synthetic motion that must not turn the view.
    look_suppress_until: Instant,
    /// Further raw motion events to drop after the time window. The first
    /// relative event after a pointer lock reports the jump from the cursor's
    /// old position, not real mouse movement.
    motion_events_to_ignore: u32,
    /// Camera pose that produced the G-buffer the current pick reads.
    last_camera: sdf_core::Camera,
    backend: Backend,
    brickmap_mode: BrickmapRenderMode,
    output: OutputSize,
    dense_grid: u32,
    debug: DebugView,

    /// Brick-grid crop of the large world: world-space side of the baked box.
    /// One 64³ grid cannot cover 2 km at useful detail, so the viewer bakes a
    /// crop around the camera and rebakes when the camera leaves it.
    world_crop: f64,
    /// Domain the current brickmap was planned in, if it is a world crop.
    world_domain: Option<BrickmapDomain>,
    /// Follow the camera with the incremental clipmap update.
    clipmap_streaming: bool,
    /// Edge bricks a streaming frame may plan and bake.
    stream_budget: usize,
    /// Soft CPU planning slice, in milliseconds.
    stream_plan_budget_ms: f64,
    /// Copy coincident-lattice bricks instead of baking them twice.
    edit_alias_coincident: bool,
    /// Threads for the edit-planning worker; `0` picks from the machine.
    edit_worker_threads: usize,
    camera_work_budget_ms: Option<f64>,
    /// Metres per second for WASD flight; `None` scales with orbit distance.
    fly_speed: Option<f64>,
    /// Forward focus bias as a fraction of the world's level-0 extent.
    focus_bias: f64,
    /// Largest focus chase step for streaming, in metres.
    stream_focus_step: f64,
    /// Entering-band cap for the streaming update.
    stream_max_edge: usize,
    /// Largest recenter that may share a transaction with an edit. A short
    /// animation needs edits and camera work in the same transaction, or they
    /// alternate and both starve.
    stream_combine_limit: usize,
    interleave_camera_edits: bool,
    split_recenter: bool,
    latest_camera: bool,
    /// Last skipped-recenter count seen, for the "fast flight" status.
    last_stream_skipped: u64,
    /// Headless validation autopilot: metres per second along the view.
    autopilot: Option<f64>,
    /// Stop the autopilot after this many frames.
    autopilot_stop: Option<u64>,
    autopilot_look_back: bool,
    autopilot_return: bool,
    autopilot_teleport: Option<Vec3>,
    autopilot_level: bool,
    autopilot_brush: bool,
    next_autopilot_spray: Option<Instant>,
    brush_trace: Option<(Duration, Option<Duration>)>,
    renderer: Option<Renderer>,
    texture_id: Option<egui::TextureId>,
    /// Texture ids freed after the current frame's egui pass is submitted.
    retired_textures: Vec<egui::TextureId>,
    needs_rebuild: bool,
    /// A live edit transaction still has queued work; keep pumping frames even
    /// in on-demand mode.
    stream_working: bool,
    /// Last live-edit failure, kept for the HUD.
    edit_failed: Option<String>,
    /// Continuous-animation demo, when one is running.
    animation: Option<AnimationDemo>,
    animation_frame_at: Instant,
    /// Shared namespace for authored and demo revisions sent to the renderer.
    revision_generation: u64,
    /// Scenario the next demo starts (also the object-count source).
    animation_scenario: AnimationScenario,
    /// A requested scenario change waiting for the previous removals to drain.
    animation_pending: Option<AnimationScenario>,

    live: bool,
    /// Performance panel visibility; hidden by default (P).
    show_perf: bool,
    camera_dirty: bool,
    render_needed: bool,
    frame_index: u64,
    trace: Option<ViewerTrace>,
    /// Opt-in edit-pipeline event log (`SDF_EDIT_TRACE`).
    edit_trace: Option<EditTrace>,
    /// Opt-in GPU span log (`SDF_GPU_SPANS`), one JSON object per line.
    gpu_span_trace: Option<std::io::BufWriter<std::fs::File>>,
    /// Viewer-side edit attempt counter.
    stamp_seq: u64,
    /// Sphere stamps authored since the last frozen revision.
    pending_brush_stamps: Vec<u64>,
    /// Most recent revision already reported as presented.
    last_presented_revision: u64,
    /// Revision the last successful render traced, for the edit event log when
    /// no frame trace is enabled.
    last_rendered_revision: u64,
    /// Deterministic held-brush sequence (`SDF_BRUSH_FIXED=1`).
    fixed_brush: Option<FixedBrush>,
    pipelined: bool,
    pending_gpu_frame: Option<PendingGpuFrame>,
    status: String,

    last_ms: f64,
    history: VecDeque<f64>,
    started: Instant,

    capture_requested: bool,
    snapshot_path: PathBuf,
    /// Frame index at which a requested snapshot is taken (`SDF_SNAPSHOT_FRAME`).
    snapshot_frame: u64,
    /// `SDF_EXIT_AFTER_FRAMES`: render N frames, print a summary, and exit.
    /// Used for smoke tests; unset in normal interactive use.
    exit_after_frames: Option<u64>,
}

/// Documentation/UI snapshot of the egui frame. Verification captures are UI-free
/// and come from the headless renderer, not this path.
struct Capture {
    /// Kept alive until the copy command has been submitted.
    _texture: wgpu::Texture,
    buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    bytes_per_row: u32,
}

struct PendingGpuFrame {
    submission: wgpu::SubmissionIndex,
    trace_frame: Option<u64>,
    timed_out: bool,
}

/// Write one edit-pipeline event, leaving the log off after a write fails.
fn write_trace_event(trace: &mut Option<EditTrace>, mut event: EditEvent) {
    let Some(writer) = trace.as_mut() else {
        return;
    };
    if event.t_us == 0 {
        event.t_us = writer.now();
    }
    if let Err(error) = writer.write(event) {
        eprintln!("edit trace write failed: {error}");
        *trace = None;
    }
}

/// Record the stream work a redraw performed: CPU planning worker, per-level
/// bakes, and publication. A free function so the caller can hold a mutable
/// borrow of the renderer.
fn record_edit_step(trace: &mut Option<EditTrace>, frame: u64, step: &sdf_gpu::StreamStep) {
    if trace.is_none() {
        return;
    }
    if let Some(worker) = &step.edit_worker {
        write_trace_event(
            trace,
            EditEvent {
                event: "worker",
                frame,
                revision: Some(worker.revision),
                level: Some(worker.levels as u32),
                bricks: Some(worker.bricks as u64),
                active_refs: Some(worker.active_refs),
                host_us: Some((worker.ms * 1000.0) as u64),
                threads: Some(worker.timings.threads),
                note: "cpu plan",
                ..Default::default()
            },
        );
        for (note, ms) in [
            ("planner", worker.timings.planner_ms),
            ("occupancy", worker.timings.occupancy_ms),
            ("active", worker.timings.active_ms),
            ("bounds", worker.timings.bounds_ms),
        ] {
            write_trace_event(
                trace,
                EditEvent {
                    event: "worker",
                    frame,
                    revision: Some(worker.revision),
                    host_us: Some((ms * 1000.0) as u64),
                    note,
                    ..Default::default()
                },
            );
        }
    }
    let revision = step
        .published
        .as_ref()
        .map(|published| published.revision)
        .or(Some(step.revision));
    for stats in &step.bake_levels {
        write_trace_event(
            trace,
            EditEvent {
                event: "bake",
                frame,
                revision,
                level: Some(stats.level),
                bricks: Some(stats.bricks as u64),
                active_refs: Some(stats.active_refs as u64),
                chunks: Some(stats.chunks as u32),
                copied: Some(stats.copied),
                host_us: Some(stats.host_submit_us),
                backlog: Some(step.queued_revisions),
                note: "level",
                ..Default::default()
            },
        );
    }
    if let Some(published) = &step.published {
        write_trace_event(
            trace,
            EditEvent {
                event: "publish",
                frame,
                revision: Some(published.revision),
                bricks: Some(published.baked_slots.len() as u64),
                bytes: Some(published.upload_bytes),
                backlog: Some(step.queued_revisions),
                atlas_in_use: Some(step.atlas_in_use),
                note: if published.edited { "edit" } else { "camera" },
                ..Default::default()
            },
        );
    }
    if step.failed.is_some() {
        write_trace_event(
            trace,
            EditEvent {
                event: "rejected",
                frame,
                revision: Some(step.revision),
                backlog: Some(step.queued_revisions),
                note: "refused",
                ..Default::default()
            },
        );
    }
}

/// Deterministic held-brush stamp sequence (`SDF_BRUSH_FIXED=1`).
///
/// Wall-clock spraying emits a different number and spacing of stamps when a
/// configuration redraws more slowly. This walks a fixed world-space list, one
/// stamp every `every` redraws, so both configurations see the same edits.
struct FixedBrush {
    origin: Vec3,
    dir: Vec3,
    next: usize,
    every: u64,
    limit: usize,
}

impl State {
    fn new(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("create_surface: {e}"))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .map_err(|e| format!("request_adapter: {e:?}"))?;
        // The generated worlds ask for a 768³ atlas, whose 452 MiB staging
        // buffer exceeds wgpu's conservative default limits. Raise them to the
        // adapter's real capability when it supports that allocation.
        let atlas_staging = 768u64 * 768 * 768;
        let supported = adapter.limits();
        let mut limits = wgpu::Limits::default();
        if supported.max_buffer_size >= atlas_staging
            && u64::from(supported.max_storage_buffer_binding_size) >= atlas_staging
        {
            limits.max_buffer_size = atlas_staging;
            limits.max_storage_buffer_binding_size = atlas_staging as u32;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sdf-app"),
            required_features: sdf_gpu::timestamp_features(&adapter),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("request_device: {e:?}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| "surface has no formats".to_string())?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Opaque),
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        let snapshot_path = std::env::var_os("SDF_SNAPSHOT_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("artifacts/app_snapshot.ppm"));
        let capture_requested = std::env::var_os("SDF_SNAPSHOT_ON_START").is_some();
        // egui needs a couple of frames to settle panel auto-sizing; later frames
        // also give the HUD a settled average.
        let snapshot_frame = std::env::var("SDF_SNAPSHOT_FRAME")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(2)
            .max(2);

        let scene_id = std::env::var("SDF_SCENE")
            .ok()
            .and_then(|name| scene_id_from_env(&name))
            .unwrap_or(SceneId::Preset(Preset::Csg));
        let catalog = scenes::catalog();
        let scene = scenes::build(scene_id).map_err(|e| format!("scene: {e}"))?;
        scene
            .validate()
            .map_err(|e| format!("scene '{}': {e}", scene_id.label()))?;
        let tape = renderer::compile_tape(&scene, scene_id)?;

        let mut camera = OrbitCamera::default();
        if let Some(sensitivity) = std::env::var("SDF_LOOK_SENSITIVITY")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|sensitivity| *sensitivity > 0.0)
        {
            camera.look_sensitivity = sensitivity;
        }
        if scene_id.is_world() {
            // Same rule as `load_scene`: a generated world's AABB is the wrong
            // thing to frame. Start at its committed hero pose.
            let pose = world_pose(scene_id);
            camera.look_from(pose.eye, pose.target);
        } else if let Some(pose) = example_pose(scene_id.example_name()) {
            camera.look_from(pose.eye, pose.target);
        } else {
            camera.frame(scene.aabb());
        }

        // Debug view is selectable headlessly so captures can show depth,
        // normals, or step counts without clicking.
        let debug = std::env::var("SDF_DEBUG")
            .ok()
            .and_then(|name| {
                DebugView::from_name(&name.to_ascii_lowercase()).or_else(|| {
                    DebugView::ALL
                        .iter()
                        .copied()
                        .find(|view| view.label().eq_ignore_ascii_case(&name))
                })
            })
            .unwrap_or(DebugView::Shaded);

        let backend = std::env::var("SDF_BACKEND")
            .ok()
            .and_then(|name| backend_from_env(&name))
            .unwrap_or(if scene_id.prefers_clipmap() {
                Backend::Clipmap
            } else {
                Backend::Brickmap
            });
        let brickmap_mode = std::env::var("SDF_BRICKMAP_MODE")
            .ok()
            .and_then(|name| BrickmapRenderMode::from_name(&name))
            .unwrap_or(BrickmapRenderMode::Lossy);
        let clipmap_streaming = std::env::var("SDF_CLIPMAP_STREAM")
            .ok()
            .map(|value| value != "0")
            .unwrap_or(scene_id.prefers_clipmap());
        let stream_budget = std::env::var("SDF_STREAM_BUDGET")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|budget| *budget > 0)
            .unwrap_or(8192);
        let plan_budget_override = std::env::var("SDF_STREAM_PLAN_MS")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|budget| budget.is_finite())
            .map(|budget| budget.clamp(0.0, 60_000.0));
        let stream_plan_budget_ms = plan_budget_override.unwrap_or(2.0);
        // Copy a coincident-lattice level's bricks instead of baking them twice.
        let edit_alias_coincident = std::env::var("SDF_EDIT_ALIAS").as_deref() != Ok("0");
        // Threads for the edit-planning worker; 0 picks from the machine.
        let edit_worker_threads = std::env::var("SDF_EDIT_WORKER_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        // The camera lane is separate from the edit lane. Regionized production
        // coverage prefers 4 ms; whole rings need 6 ms to keep publishing.
        // Explicit overrides still win.
        let regionized = !matches!(
            clipmap_coverage(scene_id, clipmap_streaming),
            sdf_core::Coverage::Ring
        );
        let camera_budget_override = std::env::var("SDF_STREAM_CAMERA_MS")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|budget| budget.is_finite())
            .map(|budget| budget.clamp(0.0, 60_000.0));
        let camera_work_budget_ms =
            (std::env::var("SDF_STREAM_CAMERA_WORK_BUDGET").as_deref() != Ok("0")).then_some(
                plan_budget_override
                    .or(camera_budget_override)
                    .unwrap_or(if regionized { 4.0 } else { 6.0 }),
            );
        // The world is 2 km across; the old distance-scaled fly speed crossed
        // it at ~63 m/s, far faster than the edge bake can follow.
        let fly_speed = scene_fly_speed(scene_id);
        let autopilot = std::env::var("SDF_AUTOPILOT")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|speed| *speed > 0.0);
        let autopilot_stop = std::env::var("SDF_AUTOPILOT_FRAMES")
            .ok()
            .and_then(|value| value.parse::<u64>().ok());
        let autopilot_look_back = std::env::var("SDF_AUTOPILOT_LOOK_BACK").as_deref() == Ok("1");
        let autopilot_return = std::env::var("SDF_AUTOPILOT_RETURN").as_deref() == Ok("1");
        let autopilot_teleport = std::env::var("SDF_AUTOPILOT_TELEPORT_M")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|distance| distance.is_finite() && *distance > 0.0)
            .map(|distance| Vec3::X * distance);
        if let Some(offset) = autopilot_teleport {
            camera.target -= offset;
        }
        let autopilot_brush = std::env::var("SDF_AUTOPILOT_BRUSH").as_deref() == Ok("1");
        let autopilot_level =
            autopilot_brush || std::env::var("SDF_AUTOPILOT_LEVEL").as_deref() == Ok("1");
        if autopilot_level && autopilot.is_some() {
            let eye = camera.eye();
            let forward = camera.forward();
            let aim = Vec3::new(forward.x, -0.32, forward.z).normalize();
            camera.look_from(eye, eye + aim * camera.distance);
        }
        let focus_bias = std::env::var("SDF_FOCUS_BIAS")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|bias| *bias >= 0.0)
            .unwrap_or(0.1)
            .clamp(0.0, 0.75);
        let stream_focus_step = std::env::var("SDF_STREAM_STEP")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|step| *step > 0.0)
            .unwrap_or(1.0)
            .max(0.05);
        let stream_max_edge = std::env::var("SDF_STREAM_MAX_EDGE")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|edge| *edge > 0)
            .unwrap_or(60_000);
        let stream_combine_limit = std::env::var("SDF_STREAM_COMBINE")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|limit| *limit > 0)
            .unwrap_or(65_536);

        let scripted = Self::edits_from_env();
        let scripted_frame = std::env::var("SDF_EDIT_AT")
            .ok()
            .and_then(|value| value.parse::<u64>().ok());
        let undo_frame = std::env::var("SDF_UNDO_AT")
            .ok()
            .and_then(|value| value.parse::<u64>().ok());
        // Keep a world's flat ordered list as the session base: the viewer's
        // product representation, not a re-flattened composed node.
        let session = if scene_id.is_world() {
            EditSession::from_edit_list(scenes::world_edit_list(scene_id).clone())
        } else {
            EditSession::new(scene.clone()).map_err(|error| format!("edit session: {error}"))?
        };
        let trace = std::env::var_os("SDF_VIEWER_TRACE")
            .map(|path| {
                ViewerTrace::open(PathBuf::from(path).as_path())
                    .map_err(|error| format!("open viewer trace: {error}"))
            })
            .transpose()?;
        let edit_trace = std::env::var_os("SDF_EDIT_TRACE")
            .map(|path| {
                EditTrace::open(PathBuf::from(path).as_path())
                    .map_err(|error| format!("open edit trace: {error}"))
            })
            .transpose()?;
        let gpu_span_trace = std::env::var_os("SDF_GPU_SPANS")
            .map(|path| {
                std::fs::File::create(PathBuf::from(path))
                    .map(std::io::BufWriter::new)
                    .map_err(|error| format!("open GPU span log: {error}"))
            })
            .transpose()?;
        let mut state = Self {
            window,
            surface,
            device,
            queue,
            config,
            egui_ctx,
            egui_state,
            egui_renderer,
            catalog,
            scene_id,
            scene: scene.clone(),
            base_scene: scene,
            session,
            last_edit: None,
            scene_dirty: false,
            scripted_edits: if scripted_frame.is_some() {
                scripted.clone()
            } else {
                Vec::new()
            },
            scripted_frame,
            undo_frame,
            tool: EditTool::Off,
            last_tool: EditTool::Union,
            tool_before_cut_pipe: EditTool::Off,
            next_spray: None,
            brush: 0.5,
            brush_smoothness: 25.0,
            tape,
            last_camera: camera.to_camera(),
            camera,
            player: None,
            jump_requested: false,
            first_person: std::env::var("SDF_FIRST_PERSON")
                .ok()
                .is_some_and(|value| value != "0"),
            mouse_look: false,
            has_been_focused: false,
            raw_look: (0.0, 0.0),
            look_suppress_until: Instant::now(),
            motion_events_to_ignore: 0,
            backend,
            brickmap_mode,
            output: OutputSize::W720p,
            dense_grid: 256,
            debug,
            world_crop: std::env::var("SDF_WORLD_CROP")
                .ok()
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|extent| *extent >= 64.0)
                .unwrap_or(512.0),
            world_domain: None,
            clipmap_streaming,
            stream_budget,
            stream_plan_budget_ms,
            edit_alias_coincident,
            edit_worker_threads,
            camera_work_budget_ms,
            fly_speed,
            focus_bias,
            stream_focus_step,
            stream_max_edge,
            stream_combine_limit,
            interleave_camera_edits: std::env::var("SDF_STREAM_INTERLEAVE").as_deref() == Ok("1"),
            split_recenter: std::env::var("SDF_STREAM_SPLIT_RECENTER").as_deref() != Ok("0"),
            latest_camera: std::env::var("SDF_STREAM_LATEST_CAMERA").as_deref() != Ok("0"),
            last_stream_skipped: 0,
            autopilot,
            autopilot_stop,
            autopilot_look_back,
            autopilot_return,
            autopilot_teleport,
            autopilot_level,
            autopilot_brush,
            next_autopilot_spray: None,
            brush_trace: None,
            renderer: None,
            texture_id: None,
            retired_textures: Vec::new(),
            needs_rebuild: true,
            stream_working: false,
            edit_failed: None,
            animation: None,
            animation_frame_at: Instant::now(),
            revision_generation: 0,
            animation_scenario: AnimationScenario::TrailingUnion,
            animation_pending: None,
            live: true,
            show_perf: std::env::var("SDF_SHOW_PERF")
                .ok()
                .is_some_and(|value| value != "0"),
            camera_dirty: true,
            render_needed: true,
            frame_index: 0,
            trace,
            edit_trace,
            gpu_span_trace,
            stamp_seq: 0,
            pending_brush_stamps: Vec::new(),
            last_presented_revision: 0,
            last_rendered_revision: 0,
            fixed_brush: None,
            pipelined: std::env::var("SDF_VIEWER_PIPELINED").as_deref() != Ok("0"),
            pending_gpu_frame: None,
            status: "building renderer…".to_string(),
            last_ms: 0.0,
            history: VecDeque::with_capacity(HISTORY_LEN),
            started: Instant::now(),
            capture_requested,
            snapshot_path,
            snapshot_frame,
            exit_after_frames: std::env::var("SDF_EXIT_AFTER_FRAMES")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .filter(|limit| *limit > 0),
        };
        // Select the scenario before autostart: the demo captures the scenario
        // name when it starts, so reading the environment afterwards would
        // start the default trailing-union route instead of the requested one.
        if let Ok(name) = std::env::var("SDF_ANIM_SCENARIO") {
            match AnimationScenario::from_name(name.trim()) {
                Some(scenario) => state.animation_scenario = scenario,
                None => eprintln!(
                    "SDF_ANIM_SCENARIO={name:?} matched no scenario; keeping {}",
                    state.animation_scenario.name()
                ),
            }
        }
        if std::env::var("SDF_ANIM_AUTOSTART").as_deref() == Ok("1") {
            state.start_animation(state.animation_scenario);
        }
        state.set_title();
        if state.first_person {
            // `SDF_FIRST_PERSON=1` starts with the first-person presentation
            // for snapshots; the pointer grab only happens on an explicit F.
            state.window.set_cursor_visible(false);
        }
        // Scripted edits, applied through the same path a click takes. When
        // `SDF_EDIT_AT` is set they wait for a live frame, which exercises the
        // streaming edit path rather than the startup build.
        if scripted_frame.is_none() {
            for (op, centre, radius) in scripted {
                state.apply_edit(op, centre, radius);
            }
        }
        Ok(state)
    }

    fn set_title(&self) {
        let mode = if self.backend == Backend::Brickmap {
            format!(" — {}", self.brickmap_mode.short())
        } else {
            String::new()
        };
        self.window.set_title(&format!(
            "SDF viewer — {} — {}{} — {}",
            self.scene_id.label(),
            self.backend.short(),
            mode,
            self.output.label()
        ));
    }

    fn toggle_brickmap_mode(&mut self) {
        if self.backend != Backend::Brickmap {
            return;
        }
        let mode = match self.brickmap_mode {
            BrickmapRenderMode::Exact => BrickmapRenderMode::Lossy,
            BrickmapRenderMode::Lossy => BrickmapRenderMode::Exact,
        };
        self.apply_brickmap_mode(mode);
    }

    /// Switch brickmap hit mode in place (no rebuild/rebake) and request one frame.
    fn apply_brickmap_mode(&mut self, mode: BrickmapRenderMode) {
        if self.brickmap_mode == mode {
            return;
        }
        self.brickmap_mode = mode;
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.set_brickmap_mode(mode);
        }
        self.render_needed = true;
        self.set_title();
        self.status = format!("brickmap mode: {}", mode.label());
        self.window.request_redraw();
    }

    fn set_walking(&mut self, enabled: bool) {
        self.player = enabled.then(PlayerPhysics::default);
        self.jump_requested = false;
        if let Some(pose) = example_walk_pose(self.scene_id.example_name()).filter(|_| enabled) {
            self.camera.look_from(pose.eye, pose.target);
            self.camera_dirty = true;
        }
        self.status = if enabled {
            "walking · WASD moves · Space jumps".to_string()
        } else {
            "flight · WASD moves · Q/E lowers or raises the camera".to_string()
        };
        self.window.request_redraw();
    }

    fn reset_player(&mut self) {
        if let Some(player) = self.player.as_mut() {
            *player = PlayerPhysics::default();
        }
        self.jump_requested = false;
    }

    /// Enter or leave first-person mode.
    ///
    /// First person locks and hides the pointer, switches the view to mouse
    /// look, and preserves the current eye and view direction so the camera
    /// does not jump when toggling.
    fn set_first_person(&mut self, enabled: bool) {
        if self.first_person == enabled {
            return;
        }
        self.first_person = enabled;
        self.raw_look = (0.0, 0.0);
        self.motion_events_to_ignore = 0;
        if enabled {
            // Entering first person is itself proof the window had focus.
            self.has_been_focused = true;
            // Warp and lock before hiding: `set_cursor_position` re-associates
            // the pointer with the mouse on macOS, so it must run first.
            self.look_suppress_until = Instant::now() + Duration::from_millis(100);
            self.centre_pointer();
            self.mouse_look = self.window.set_cursor_grab(CursorGrabMode::Locked).is_ok();
            self.window.set_cursor_visible(false);
            if self.mouse_look {
                self.motion_events_to_ignore = 1;
            }
        } else {
            if self.mouse_look {
                let _ = self.window.set_cursor_grab(CursorGrabMode::None);
            }
            self.mouse_look = false;
            self.window.set_cursor_visible(true);
        }
        self.status = if !enabled && self.player.is_some() {
            "walking · drag to look · F locks the pointer".to_string()
        } else if !enabled {
            "orbit camera · drag to orbit · Shift+drag to pan".to_string()
        } else if self.mouse_look {
            "first person · move the mouse to look · F/esc releases the pointer · T edit · P performance".to_string()
        } else {
            "first person · pointer lock unavailable · drag to look · F/esc to exit".to_string()
        };
        self.window.request_redraw();
    }

    /// Move the (hidden) pointer to the middle of the window.
    ///
    /// Used when entering first person so the locked pointer (and therefore an
    /// edit click) starts in the viewport, even if the toggle was clicked in the
    /// top panel.
    fn centre_pointer(&self) {
        let size = self.window.inner_size();
        if size.width > 0 && size.height > 0 {
            let _ = self
                .window
                .set_cursor_position(winit::dpi::PhysicalPosition::new(
                    size.width / 2,
                    size.height / 2,
                ));
        }
    }

    /// Toggle edit mode off and back to the last add/cut tool.
    fn toggle_edit_tool(&mut self) {
        self.set_edit_tool(self.tool.toggled(self.last_tool));
    }

    /// Switch the edit brush between add and cut, turning editing on if needed.
    fn swap_edit_tool(&mut self) {
        let tool = if self.tool == EditTool::Off {
            self.last_tool
        } else {
            self.tool
        };
        self.set_edit_tool(tool.swapped());
    }

    fn set_edit_tool(&mut self, tool: EditTool) {
        if tool == EditTool::CutPipe && self.tool != EditTool::CutPipe {
            self.tool_before_cut_pipe = self.tool;
        }
        self.tool = tool;
        self.next_spray = None;
        if !matches!(tool, EditTool::Off | EditTool::CutPipe) {
            self.last_tool = tool;
        }
        self.status = match tool {
            EditTool::Off => "edit mode: off".into(),
            EditTool::CutPipe => "cut pipe active · K turns it off".into(),
            tool => format!(
                "edit mode: {} · press to place, hold to spray",
                tool.label()
            ),
        };
        self.render_needed = true;
        self.window.request_redraw();
    }

    fn load_scene(&mut self, id: SceneId) {
        if id == self.scene_id || self.animation.is_some() {
            return;
        }
        match scenes::build(id) {
            Ok(scene) => match renderer::compile_tape(&scene, id) {
                Ok(tape) => {
                    self.scene_id = id;
                    self.brush = Self::default_brush(&scene);
                    self.base_scene = scene.clone();
                    self.session = if id.is_world() {
                        EditSession::from_edit_list(scenes::world_edit_list(id).clone())
                    } else {
                        match EditSession::new(scene.clone()) {
                            Ok(session) => session,
                            Err(error) => {
                                self.status = format!("edit session: {error}");
                                return;
                            }
                        }
                    };
                    self.pending_brush_stamps.clear();
                    self.last_edit = None;
                    self.scene_dirty = false;
                    self.stream_working = false;
                    self.edit_failed = None;
                    self.scene = scene;
                    self.tape = tape;
                    self.world_domain = None;
                    // Streaming and fly speed were decided at startup from the
                    // initial scene. Re-evaluate them when the scene changes,
                    // or selecting large_world after launch silently keeps the
                    // static clipmap and the 63 m/s distance-scaled fly speed.
                    self.clipmap_streaming = std::env::var("SDF_CLIPMAP_STREAM")
                        .ok()
                        .map(|value| value != "0")
                        .unwrap_or(id.prefers_clipmap());
                    self.fly_speed = scene_fly_speed(id);
                    if id.prefers_clipmap() && self.backend == Backend::Brickmap {
                        self.backend = Backend::Clipmap;
                    }
                    if id.is_world() {
                        // Framing a world's AABB would put the camera outside
                        // it. Use the committed hero pose.
                        let pose = world_pose(id);
                        self.camera.look_from(pose.eye, pose.target);
                    } else if let Some(pose) = self.example_camera_pose() {
                        self.camera.look_from(pose.eye, pose.target);
                    } else {
                        self.camera.frame(self.scene.aabb());
                    }
                    self.reset_player();
                    self.history.clear();
                    self.needs_rebuild = true;
                    self.render_needed = true;
                    self.camera_dirty = true;
                    self.set_title();
                    self.status = format!("loading {}…", id.label());
                }
                Err(e) => self.status = e,
            },
            Err(e) => self.status = e,
        }
    }

    fn frame_scene(&mut self) {
        if !self.ensure_scene() {
            return;
        }
        let bounds = match self.world_domain {
            Some(domain) => domain.aabb(),
            None => self.scene.aabb(),
        };
        self.camera.frame(bounds);
        self.reset_player();
        self.camera_dirty = true;
        self.render_needed = true;
        self.window.request_redraw();
    }

    fn reset_camera(&mut self) {
        self.camera.reset();
        self.reset_player();
        if let Some(pose) = self.example_camera_pose() {
            self.camera.look_from(pose.eye, pose.target);
        }
        self.camera_dirty = true;
    }

    fn example_camera_pose(&self) -> Option<sdf_core::CameraPose> {
        let name = self.scene_id.example_name();
        example_walk_pose(name)
            .filter(|_| self.player.is_some())
            .or_else(|| example_pose(name))
    }

    /// `SDF_EDITS="add:x,y,z,r;cut:x,y,z,r"` applies edits at startup.
    ///
    /// The click path is awkward to drive from a script, so this is how an edit
    /// sequence gets captured or smoke-tested headlessly. It goes through the
    /// same [`Self::apply_edit`] the tool uses.
    fn edits_from_env() -> Vec<(EditOp, Vec3, f64)> {
        let Ok(spec) = std::env::var("SDF_EDITS") else {
            return Vec::new();
        };
        let mut edits = Vec::new();
        for entry in spec.split(';').filter(|entry| !entry.trim().is_empty()) {
            let Some((kind, rest)) = entry.split_once(':') else {
                continue;
            };
            let numbers: Vec<f64> = rest
                .split(',')
                .filter_map(|value| value.trim().parse().ok())
                .collect();
            if numbers.len() != 4 {
                continue;
            }
            let op = if kind.trim().eq_ignore_ascii_case("cut") {
                EditOp::Subtract
            } else {
                EditOp::Union
            };
            edits.push((
                op,
                Vec3::new(numbers[0], numbers[1], numbers[2]),
                numbers[3],
            ));
        }
        edits
    }

    /// A brush that reads on this scene: 0.5% of its extent.
    fn default_brush(scene: &Node) -> f64 {
        let extent = scene.aabb().size().max_element();
        (extent * 0.005).clamp(0.02, 20.0)
    }

    /// Compose the session scene and recompile its tape if an edit made it
    /// stale. Returns false when the composed scene cannot compile.
    fn ensure_scene(&mut self) -> bool {
        if !self.scene_dirty {
            return true;
        }
        let started = Instant::now();
        let scene = self
            .animation
            .as_ref()
            .map_or(&self.session, |demo| &demo.session)
            .scene();
        match renderer::compile_tape(&scene, self.scene_id) {
            Ok(tape) => {
                self.scene = scene;
                self.tape = tape;
                self.scene_dirty = false;
                log::debug!("recomposed scene in {} ms", started.elapsed().as_millis());
                true
            }
            Err(error) => {
                self.status = format!("edit rejected: {error}");
                false
            }
        }
    }

    /// Place a sphere at `centre` through the ordered edit session.
    ///
    /// A streaming clipmap publishes the new revision in place. Every other
    /// backend keeps the Phase 7 behavior and rebuilds.
    fn apply_edit(&mut self, op: EditOp, centre: Vec3, radius: f64) -> Option<u64> {
        if !self.allow_authored_edit() {
            return None;
        }
        self.flush_brush_batch();
        self.author_sphere(op, centre, radius);
        self.after_edit()
    }

    fn author_sphere(&mut self, op: EditOp, centre: Vec3, radius: f64) {
        let node = Node::translate(centre, Node::sphere(radius));
        self.session.add(op, node);
        self.last_edit = Some(LastEdit { op, centre, radius });
        self.scene_dirty = true;
    }

    /// Undo the most recent edit command (which may be an add, cut, move, or a
    /// parameter change) by applying its inverse.
    fn undo_edit(&mut self) -> Option<u64> {
        if !self.allow_authored_edit() {
            return None;
        }
        self.flush_brush_batch();
        if self.session.undo() {
            self.last_edit = None;
            let revision = self.after_edit();
            self.window.request_redraw();
            revision
        } else {
            None
        }
    }

    /// Reset the session to the loaded scene.
    fn clear_edits(&mut self) {
        if !self.allow_authored_edit() {
            return;
        }
        let session = if self.scene_id.is_world() {
            Ok(EditSession::from_edit_list(
                scenes::world_edit_list(self.scene_id).clone(),
            ))
        } else {
            EditSession::new(self.base_scene.clone()).map_err(|error| error.to_string())
        };
        match session {
            Ok(session) => {
                self.session = session;
                self.pending_brush_stamps.clear();
                self.last_edit = None;
                self.edit_failed = None;
                self.scene_dirty = true;
                if !self.ensure_scene() {
                    return;
                }
                self.needs_rebuild = true;
                self.render_needed = true;
                self.stream_working = false;
                self.window.request_redraw();
            }
            Err(error) => self.status = format!("clear edits: {error}"),
        }
    }

    fn allow_authored_edit(&mut self) -> bool {
        if self.animation.is_some() {
            self.status = "stop animation before editing the scene".to_string();
            self.window.request_redraw();
            return false;
        }
        true
    }

    /// Start/stop the continuous-animation demo (N).
    fn toggle_animation(&mut self) {
        if self.animation.is_some() {
            self.stop_animation();
            self.animation_pending = None;
        } else {
            self.start_animation(self.animation_scenario);
        }
    }

    /// Install the scenario's movers and run it against the streaming clipmap.
    fn start_animation(&mut self, scenario: AnimationScenario) {
        if self.animation.is_some() {
            return;
        }
        self.flush_brush_batch();
        // The capsule fixture is authored against the generated seed-0 world's
        // ground and hero pose; switch there instead of cutting empty space in
        // an unrelated preset.
        if scenario.is_capsule() && self.scene_id != SceneId::LargeWorld {
            self.load_scene(SceneId::LargeWorld);
            if self.scene_id != SceneId::LargeWorld {
                return;
            }
        }
        if self.backend != Backend::Clipmap {
            self.backend = Backend::Clipmap;
            self.needs_rebuild = true;
        }
        if !self.clipmap_streaming {
            // The demo only makes sense on the incremental stream; a rebuild
            // with streaming enabled is cheaper than forcing it in place.
            self.clipmap_streaming = true;
            self.needs_rebuild = true;
        }
        // A camera-only transaction is fine. An unpublished authored command
        // requires a fresh baseline so a rejected first pose cannot drop it.
        if let Some(renderer) = self.renderer.as_mut() {
            if renderer
                .clipmap_published_revision()
                .as_ref()
                .map(|revision| revision.number)
                != Some(self.revision_generation)
                || renderer.clipmap_edit_failed().is_some()
            {
                self.needs_rebuild = true;
            }
            renderer.set_edit_plan_chunk(self.stream_budget.min(4096));
        }
        self.animation_scenario = scenario;
        let demo = AnimationDemo::new(scenario, &self.session, self.revision_generation);
        self.scene_dirty = true;
        self.animation = Some(demo);
        self.animation_frame_at = Instant::now();
        self.live = true;
        self.stream_working = true;
        self.render_needed = true;
        self.camera_dirty = true;
        self.status = format!(
            "animation · {} · {} object(s) · 60 Hz desired",
            scenario.name(),
            scenario.mover_count() + scenario.cutter_count()
        );
        self.egui_ctx.request_repaint();
        self.window.request_redraw();
    }

    /// Stop is a desired state: drain the admitted pose before removing it.
    fn stop_animation(&mut self) {
        let Some(demo) = self.animation.as_mut() else {
            return;
        };
        demo.request_stop();
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.discard_queued_edits();
        }
        self.stream_working = true;
        self.render_needed = true;
        self.status = "animation stopping · draining published removals".to_string();
        self.egui_ctx.request_repaint();
        self.window.request_redraw();
    }

    /// Queue a scenario change: removals publish first, then the new movers.
    fn queue_animation_scenario(&mut self, scenario: AnimationScenario) {
        self.animation_scenario = scenario;
        if self.animation.is_some() {
            self.stop_animation();
            self.animation_pending = Some(scenario);
        } else {
            self.start_animation(scenario);
        }
    }

    fn animation_row(&mut self, ui: &mut egui::Ui) {
        let active = self.animation.is_some();
        let choices = viewer_animation_choices(self.scene_id == SceneId::LargeWorld);
        let mut toggle = false;
        let mut chosen = None;
        let mut play = false;
        let mut step = false;
        let mut reset = false;
        ui.horizontal(|ui| {
            ui.label("Animate");
            if ui
                .button(if active { "Stop" } else { "Start" })
                .on_hover_text("Start or stop the continuous-animation demo (N)")
                .clicked()
            {
                toggle = true;
            }
            if let Some(demo) = self.animation.as_mut() {
                if ui
                    .button(if demo.playing { "Pause" } else { "Play" })
                    .clicked()
                {
                    play = true;
                }
                if ui
                    .button("Step")
                    .on_hover_text("Advance one 60 Hz sample while paused")
                    .clicked()
                {
                    step = true;
                }
                if ui.button("Reset").clicked() {
                    reset = true;
                }
                ui.label("Speed");
                ui.add(
                    egui::DragValue::new(&mut demo.speed)
                        .speed(0.01)
                        .range(0.05..=8.0)
                        .suffix("×"),
                );
                ui.checkbox(&mut demo.follow_camera, "Camera path")
                    .on_hover_text("Drive the camera from the scenario route");
                ui.checkbox(&mut demo.overlay, "Dirty bricks")
                    .on_hover_text("Tint regenerated bricks in the viewport");
                ui.label(format!("{} object(s)", demo.objects()));
                if let Some(scenario) = animation_scenario_choice(ui, demo.scenario, &choices) {
                    chosen = Some(scenario);
                }
            } else {
                if let Some(scenario) =
                    animation_scenario_choice(ui, self.animation_scenario, &choices)
                {
                    chosen = Some(scenario);
                }
                ui.small("press N to start");
            }
        });
        if toggle {
            self.toggle_animation();
        }
        if let Some(scenario) = chosen {
            self.queue_animation_scenario(scenario);
        }
        if let Some(demo) = self.animation.as_mut() {
            if play {
                demo.playing = !demo.playing;
            }
            if step {
                demo.step_once();
            }
            if reset {
                demo.reset();
            }
        }
        if reset {
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.discard_queued_edits();
            }
        }
    }

    fn freeze_authored_revision(&mut self) -> sdf_core::revision::RevisionRef {
        let mut revision = self.session.freeze();
        self.revision_generation += 1;
        Arc::get_mut(&mut revision).expect("fresh revision").number = self.revision_generation;
        revision
    }

    fn can_stream_edits(&self) -> bool {
        !self.needs_rebuild
            && self
                .renderer
                .as_ref()
                .is_some_and(Renderer::supports_live_edits)
    }

    fn authored_edit_in_flight(&self) -> bool {
        self.renderer
            .as_ref()
            .and_then(Renderer::clipmap_revision)
            .is_some_and(|published| published < self.revision_generation)
    }

    fn finish_brush_batch(&mut self, revision: Option<u64>) {
        for stamp in std::mem::take(&mut self.pending_brush_stamps) {
            self.note_edit_queued(stamp, revision);
        }
    }

    fn flush_brush_batch(&mut self) {
        if !self.pending_brush_stamps.is_empty() {
            let revision = self.after_edit();
            self.finish_brush_batch(revision);
        }
    }

    /// Route a command to the live stream when possible, otherwise to a rebuild.
    /// Apply the session's pending change. Returns the authored revision number
    /// when it was queued for live streaming publication.
    fn after_edit(&mut self) -> Option<u64> {
        self.scene_dirty = true;
        if self.can_stream_edits() {
            let revision = self.freeze_authored_revision();
            let number = revision.number;
            let queued = self
                .renderer
                .as_mut()
                .is_some_and(|renderer| renderer.queue_revision(revision.clone()));
            if queued {
                self.edit_failed = None;
                self.status = format!(
                    "edit queued · revision {} · {} commands · streaming",
                    number,
                    self.session.len()
                );
                self.stream_working = true;
                self.render_needed = true;
                self.egui_ctx.request_repaint();
                self.window.request_redraw();
                return Some(number);
            }
        }
        if !self.ensure_scene() {
            return None;
        }
        self.needs_rebuild = true;
        self.render_needed = true;
        self.status = if self.session.is_empty() {
            "rebuilding the loaded scene".to_string()
        } else {
            format!(
                "{} edits · rebuilding (static backend or live edit unsupported)",
                self.session.len()
            )
        };
        self.window.request_redraw();
        None
    }

    /// The brick crop to bake, or `None` when the scene is not a world crop.
    ///
    /// The crop is snapped to whole bricks around the camera so that a rebake
    /// after moving reuses the same brick lattice.
    fn world_crop_domain(&self) -> Option<BrickmapDomain> {
        if self.scene_id != SceneId::LargeWorld || self.backend != Backend::Brickmap {
            return None;
        }
        let brick = self.world_crop / f64::from(BRICK_GRID);
        let lattice = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, brick).ok()?;
        let eye = self.camera.eye();
        let focus = Vec3::new(eye.x, WORLD_SURFACE_Y, eye.z);
        let origin = lattice.snap_origin(focus);
        BrickmapDomain::new(origin, BRICK_GRID, brick).ok()
    }

    /// Rebake when the camera leaves the middle of the baked crop.
    ///
    /// This is a full rebake of one cascade — the streaming clipmap is Phase 7.
    /// The threshold is therefore generous: rebake when the eye reaches 18% of
    /// the crop from its edge, not on every step.
    fn maybe_recenter_world(&mut self) {
        let Some(domain) = self.world_domain else {
            return;
        };
        // Horizontal only: the crop is pinned to the world's surface band, so
        // flying up must not trigger a rebake.
        let centre = domain.aabb().center();
        let eye = self.camera.eye();
        let limit = domain.side() * 0.32;
        if (eye.x - centre.x).abs() > limit || (eye.z - centre.z).abs() > limit {
            self.needs_rebuild = true;
            self.status = format!("rebaking {:.0} m crop around the camera…", self.world_crop);
        }
    }

    fn has_fixed_cake_clipmap(&self) -> bool {
        self.scene_id.example_name() == CAKE_WORLD_NAME && !self.clipmap_streaming
    }

    fn rebuild_renderer(&mut self) {
        if self.animation.is_some() {
            self.scene_dirty = true;
        }
        if !self.ensure_scene() {
            self.status = format!("{} · keeping the published renderer", self.status);
            return;
        }
        let (width, height) = self.output.dims();
        let domain = self.world_crop_domain();
        self.world_domain = domain;
        let eye = self.camera.eye();
        let forward = (self.camera.target - eye).normalize_or_zero();
        let world = scenes::world(self.scene_id);
        let cake_world = self.scene_id.example_name() == CAKE_WORLD_NAME;
        let (clipmap_base_extent, clipmap_levels) = if let Some(world) = world {
            (
                Some(world.clipmap_base_extent),
                world_moving_levels(world, self.clipmap_streaming),
            )
        } else if cake_world && self.clipmap_streaming {
            (
                Some(CAKE_WORLD_STREAM_BASE_EXTENT),
                CAKE_WORLD_STREAM_LEVELS,
            )
        } else if cake_world {
            (Some(CAKE_WORLD_CLIPMAP_EXTENT), 1)
        } else {
            (None, sdf_core::clipmap::DEFAULT_LEVEL_COUNT)
        };
        let clipmap_focus = if self.has_fixed_cake_clipmap() {
            self.scene.aabb().center()
        } else if let Some(base_extent) = clipmap_base_extent {
            eye + forward * (self.focus_bias * base_extent)
        } else {
            eye
        };
        let selective_detail = matches!(self.scene_id, SceneId::FbmWorld)
            && std::env::var("SDF_SELECTIVE_DETAIL").as_deref() != Ok("0");
        // The 500 m world uses one world-anchored patch set as its floor.
        let detail_region = selective_detail.then(|| self.scene.aabb());
        let pinned_detail = if selective_detail {
            Some(sdf_gpu::PinnedDetail::default())
        } else {
            None
        };
        // Pass the composed ordered list so a clipmap build never re-flattens
        // the scene (and so the flat large-world base keeps its edit ids).
        let composed = self
            .animation
            .as_ref()
            .map_or(&self.session, |demo| &demo.session)
            .composed_list();
        match Renderer::create(
            &self.device,
            &self.queue,
            BuildRequest {
                scene: &self.scene,
                tape: &self.tape,
                backend: self.backend,
                width,
                height,
                dense_grid: self.dense_grid,
                brickmap_mode: self.brickmap_mode,
                brickmap_domain: domain,
                clipmap_focus,
                clipmap_base_extent,
                clipmap_levels,
                clipmap_streaming: self.clipmap_streaming,
                clipmap_coverage: clipmap_coverage(self.scene_id, self.clipmap_streaming),
                detail_regions: detail_region.as_slice(),
                pinned_detail,
                edit_list: Some(&composed),
            },
            &sdf_platform_native::NATIVE,
        ) {
            Ok(mut renderer) => {
                let materials = example_materials(self.scene_id.example_name());
                if !materials.is_empty() {
                    if let Err(error) = renderer.set_materials(materials) {
                        self.status = format!("materials: {error}");
                        return;
                    }
                }
                if world_pages_enabled() && !renderer.enable_world_pages() {
                    log::warn!(
                        "world pages require a streaming clipmap with a fixed world fallback"
                    );
                }
                let revision = match self.animation.as_mut() {
                    Some(demo) => demo.rebuild_revision(),
                    None => self.freeze_authored_revision(),
                };
                self.revision_generation = self.revision_generation.max(revision.number);
                if let Err(error) = renderer.adopt_built_revision(revision) {
                    self.status = format!("renderer revision adoption failed: {error}");
                    self.needs_rebuild = true;
                    return;
                }
                if let Some(demo) = self.animation.as_mut() {
                    demo.observe_rebuilt();
                }
                renderer.set_stream_max_edge(self.stream_max_edge);
                renderer.set_combine_edit_limit(self.stream_combine_limit);
                renderer.set_interleave_camera_edits(self.interleave_camera_edits);
                renderer.set_split_recenter(self.split_recenter);
                renderer.set_latest_camera(self.latest_camera);
                if self.animation.is_some() {
                    renderer.set_edit_plan_chunk(self.stream_budget.min(4096));
                }
                renderer.set_focus_bias(self.focus_bias);
                renderer.set_stream_focus_step(self.stream_focus_step);
                renderer.set_stream_plan_budget_ms(self.stream_plan_budget_ms);
                renderer.set_plan_timing(self.trace.is_some());
                renderer.set_edit_alias_coincident(self.edit_alias_coincident);
                renderer.set_edit_worker_threads(self.edit_worker_threads);
                renderer.set_camera_work_budget(self.camera_work_budget_ms);
                self.last_stream_skipped = 0;
                if let Some(old) = self.texture_id.take() {
                    self.retired_textures.push(old);
                }
                self.texture_id = Some(self.egui_renderer.register_native_texture(
                    &self.device,
                    renderer.texture_view(),
                    wgpu::FilterMode::Linear,
                ));
                let clipmap = if self.backend == Backend::Clipmap {
                    Some((
                        renderer.details(),
                        renderer.clipmap_focus().unwrap_or(self.camera.eye()),
                    ))
                } else {
                    None
                };
                self.status = match (domain, clipmap) {
                    (_, Some((details, focus))) => format!(
                        "{} · {} · focus ({:.0}, {:.0}, {:.0}) · built in {:.0} ms",
                        details,
                        self.output.label(),
                        focus.x,
                        focus.y,
                        focus.z,
                        renderer.build_ms(),
                    ),
                    (Some(domain), None) => format!(
                        "{} · {} built in {:.0} ms · {:.0} m crop at ({:.0}, {:.0}, {:.0})",
                        renderer.backend().label(),
                        self.output.label(),
                        renderer.build_ms(),
                        domain.side(),
                        domain.origin().x,
                        domain.origin().y,
                        domain.origin().z,
                    ),
                    (None, None) => format!(
                        "{} · {} built in {:.0} ms",
                        renderer.backend().label(),
                        self.output.label(),
                        renderer.build_ms()
                    ),
                };
                self.renderer = Some(renderer);
                let revision = self.renderer.as_ref().and_then(Renderer::clipmap_revision);
                self.finish_brush_batch(revision);
                self.history.clear();
                self.edit_failed = None;
                self.stream_working = false;
                self.last_camera = self.camera.to_camera();
            }
            Err(e) => {
                // Keep the previous publication rendering rather than dropping
                // the texture: a failed deliberate rebuild must not blank the
                // view.
                self.status = if self.renderer.is_some() {
                    format!("rebuild failed: {e} · keeping the published view")
                } else {
                    format!("renderer failed: {e}")
                };
                log::error!("renderer failed: {e}");
            }
        }
        self.render_needed = true;
    }

    /// Submit one scene render. The serial path also waits for GPU completion.
    fn render_scene(&mut self, mut trace: Option<&mut FrameTrace>) {
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        let (width, height) = self.output.dims();
        // The clipmap covers ±2048 m and its lossy crossings only need a
        // millimetre; the compact scenes keep the tighter exact-path epsilon.
        let (epsilon, max_distance) = if self.backend == Backend::Clipmap {
            (1e-3, 2100.0)
        } else {
            (1e-4, 1000.0)
        };
        let settings = RenderSettings {
            width: width as usize,
            height: height as usize,
            max_steps: 256,
            epsilon,
            max_distance,
        };
        let started = Instant::now();
        let camera = self.camera.to_camera();
        if let Some(trace) = trace.as_deref_mut() {
            trace.render_start = Some(trace.at(started));
        }
        let pipe = (self.tool == EditTool::CutPipe).then(|| {
            (
                CutPipe::from_camera(&camera, self.player.is_some()),
                &self.scene,
            )
        });
        let result = renderer.render(&camera, &settings, self.debug, pipe);
        if result.is_ok() {
            if let Some(trace) = trace.as_deref_mut() {
                trace.render_submitted = Some(trace.now());
                trace.render_revision = renderer.clipmap_revision();
                trace.render_cutter_sequence = self
                    .animation
                    .as_ref()
                    .and_then(|demo| demo.published_cutter_sequence);
            }
            self.last_rendered_revision = renderer.clipmap_revision().unwrap_or(0);
            self.last_camera = camera;
            let mut image_valid = true;
            if !self.pipelined {
                match self.device.poll(wgpu::PollType::Wait) {
                    Ok(_) => {
                        if let Some(trace) = trace.as_deref_mut() {
                            trace.render_completed = Some(trace.now());
                        }
                    }
                    Err(e) => {
                        self.status = format!("GPU poll failed: {e:?}");
                        image_valid = false;
                    }
                }
            }
            if let Some(trace) = trace {
                if let Some(writer) = self.trace.as_mut() {
                    writer.image =
                        self.texture_id
                            .filter(|_| image_valid)
                            .map(|texture| RenderedImage {
                                texture,
                                render_frame: trace.frame,
                                revision: trace.render_revision,
                                cutter_sequence: trace.render_cutter_sequence,
                                width: renderer.width(),
                                height: renderer.height(),
                            });
                }
            }
        }
        self.record_frame(started.elapsed().as_secs_f64() * 1000.0);
        if let Err(e) = result {
            self.status = format!("render failed: {e}");
        }
    }

    fn record_frame(&mut self, ms: f64) {
        self.last_ms = ms;
        if self.history.len() == HISTORY_LEN {
            self.history.pop_front();
        }
        self.history.push_back(ms);
    }

    fn average_ms(&self) -> f64 {
        if self.history.is_empty() {
            return 0.0;
        }
        self.history.iter().sum::<f64>() / self.history.len() as f64
    }

    fn reconfigure(&mut self) {
        let size = self.window.inner_size();
        if size.width > 0 && size.height > 0 {
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn top_panel(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("controls").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Scene");
                ui.add_enabled_ui(self.animation.is_none(), |ui| {
                    egui::ComboBox::from_id_salt("scene")
                    .width(230.0)
                    .selected_text(self.scene_id.label())
                    .show_ui(ui, |ui| {
                        for i in 0..self.catalog.len() {
                            let entry = self.catalog[i];
                            if ui
                                .selectable_label(self.scene_id == entry.id, entry.label)
                                .clicked()
                            {
                                self.load_scene(entry.id);
                            }
                        }
                    });
                }).response.on_disabled_hover_text("Stop animation before changing scenes");

                if self.scene_id == SceneId::LargeWorld && self.backend == Backend::Brickmap {
                    ui.separator();
                    ui.label("Crop");
                    let mut extent = self.world_crop;
                    egui::ComboBox::from_id_salt("world-crop")
                        .width(88.0)
                        .selected_text(format!("{extent:.0} m"))
                        .show_ui(ui, |ui| {
                            for option in [384.0, 512.0, 1024.0, 2048.0] {
                                ui.selectable_value(&mut extent, option, format!("{option:.0} m"));
                            }
                        });
                    if extent != self.world_crop {
                        self.world_crop = extent;
                        self.needs_rebuild = true;
                    }
                    if ui
                        .button("Rebake")
                        .on_hover_text("Rebake the crop around the camera (B)")
                        .clicked()
                    {
                        self.needs_rebuild = true;
                    }
                }

                if self.backend == Backend::Clipmap {
                    ui.separator();
                    if ui
                        .button("Recenter")
                        .on_hover_text(
                            "Rebuild the clipmap around the camera (B); Phase 7 makes this incremental",
                        )
                        .clicked()
                    {
                        self.needs_rebuild = true;
                    }
                }

                ui.separator();
                ui.add_enabled_ui(self.animation.is_none(), |ui| {
                    egui::ComboBox::from_id_salt("backend")
                    .width(210.0)
                    .selected_text(self.backend.label())
                    .show_ui(ui, |ui| {
                        for backend in Backend::ALL {
                            if ui
                                .selectable_value(&mut self.backend, backend, backend.label())
                                .clicked()
                            {
                                self.needs_rebuild = true;
                                self.set_title();
                            }
                        }
                    });
                }).response.on_disabled_hover_text("Stop animation before changing backends");

                ui.separator();
                if self.backend == Backend::Brickmap {
                    ui.label("Mode");
                    let mut selected = self.brickmap_mode;
                    egui::ComboBox::from_id_salt("brickmap-mode")
                        .width(180.0)
                        .selected_text(selected.label())
                        .show_ui(ui, |ui| {
                            for mode in BrickmapRenderMode::ALL {
                                ui.selectable_value(&mut selected, mode, mode.label());
                            }
                        });
                    if selected != self.brickmap_mode {
                        self.apply_brickmap_mode(selected);
                    }
                    ui.separator();
                }
                egui::ComboBox::from_id_salt("output")
                    .width(110.0)
                    .selected_text(self.output.label())
                    .show_ui(ui, |ui| {
                        for output in OutputSize::ALL {
                            if ui
                                .selectable_value(&mut self.output, output, output.label())
                                .clicked()
                            {
                                self.needs_rebuild = true;
                                self.set_title();
                            }
                        }
                    });

                if self.backend == Backend::Dense {
                    ui.separator();
                    ui.label("Grid");
                    egui::ComboBox::from_id_salt("dense-grid")
                        .width(70.0)
                        .selected_text(format!("{}³", self.dense_grid))
                        .show_ui(ui, |ui| {
                            for grid in DENSE_GRIDS {
                                if ui
                                    .selectable_value(
                                        &mut self.dense_grid,
                                        grid,
                                        format!("{grid}³"),
                                    )
                                    .clicked()
                                {
                                    self.needs_rebuild = true;
                                }
                            }
                        });
                }

                ui.separator();
                ui.label("Edit");
                let mut tool = self.tool;
                egui::ComboBox::from_id_salt("edit-tool")
                    .width(120.0)
                    .selected_text(self.tool.label())
                    .show_ui(ui, |ui| {
                        for option in EditTool::ALL {
                            ui.selectable_value(&mut tool, option, option.label());
                        }
                    });
                if tool != self.tool {
                    self.set_edit_tool(tool);
                }
                if self.tool != EditTool::CutPipe {
                    ui.add(
                        egui::DragValue::new(&mut self.brush)
                            .speed(0.02)
                            .range(0.01..=100.0)
                            .prefix("r ")
                            .suffix(" m"),
                    )
                    .on_hover_text("Sphere radius. Press to place, hold to spray.");
                }
                if matches!(self.tool, EditTool::SmoothUnion | EditTool::SmoothSubtract) {
                    ui.add(
                        egui::Slider::new(&mut self.brush_smoothness, 0.0..=100.0)
                            .integer()
                            .suffix("%")
                            .text("Smoothness"),
                    )
                    .on_hover_text("Blend radius as a percentage of the sphere radius.");
                }
                if ui
                    .add_enabled(self.animation.is_none(), egui::Button::new("Undo edit"))
                    .on_hover_text("Remove the last edit (Z)")
                    .clicked()
                {
                    self.undo_edit();
                }
                if !self.session.is_empty() && ui.add_enabled(self.animation.is_none(), egui::Button::new("Clear edits")).clicked() {
                    self.clear_edits();
                }

                ui.separator();
                ui.checkbox(&mut self.live, "Live");
                if ui.button("Rebuild").clicked() {
                    self.needs_rebuild = true;
                }
                if ui.button("Frame").clicked() {
                    self.frame_scene();
                }
                if ui.button("Reset").clicked() {
                    self.reset_camera();
                }
                if ui.button("Snapshot").clicked() {
                    self.capture_requested = true;
                }
            });

            ui.horizontal(|ui| {
                ui.label("Debug");
                egui::ComboBox::from_id_salt("debug")
                    .width(110.0)
                    .selected_text(self.debug.label())
                    .show_ui(ui, |ui| {
                        for debug in DebugView::ALL {
                            let mut response =
                                ui.selectable_value(&mut self.debug, debug, debug.label());
                            if debug == DebugView::BrickUpdates {
                                response = response.on_hover_text(
                                    "Streaming clipmap: new bricks change hue on each publication. Older updates dim to gray.",
                                );
                            }
                            if debug == DebugView::BrickResidency {
                                response = response.on_hover_text(
                                    "Teal shows pinned detail. Amber shows streamed bricks. Gray shows fixed or analytic geometry.",
                                );
                            }
                            if response.clicked() {
                                self.render_needed = true;
                            }
                        }
                    });
                ui.separator();
                ui.toggle_value(&mut self.show_perf, "Performance")
                    .on_hover_text("Show the live frame-time panel (P)");
                let mut first_person = self.first_person;
                if ui
                    .toggle_value(&mut first_person, "First person")
                    .on_hover_text("Hide and lock the pointer; move the mouse to look (F)")
                    .changed()
                {
                    self.set_first_person(first_person);
                }
                let mut walking = self.player.is_some();
                if ui
                    .toggle_value(&mut walking, "Walk")
                    .on_hover_text("C toggles walking. WASD moves, Space jumps, F locks the pointer.")
                    .changed()
                {
                    self.set_walking(walking);
                }
                ui.separator();
                ui.small(
                    if self.player.is_some() {
                        "WASD: walk · Space: jump · C: fly · F: mouse lock · R: reset · T: edit · X: add/cut · K: cut pipe"
                    } else {
                        "Drag: orbit · shift-drag: pan · F: mouse lock · WASD: fly · C: walk · \
                         G: frame · T: edit · X: add/cut · K: cut pipe · P: perf · O: snapshot · R: reset · esc: quit"
                    },
                );
            });

            self.animation_row(ui);
            ui.label(&self.status);
        });
    }

    fn viewport(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(8, 10, 14)))
            .show(ctx, |ui| {
                let Some(id) = self.texture_id else {
                    // No image to steer yet; do not bank mouse motion for later.
                    self.raw_look = (0.0, 0.0);
                    self.next_spray = None;
                    ui.centered_and_justified(|ui| {
                        ui.label(if self.renderer.is_none() {
                            "Building renderer…"
                        } else {
                            "Rendering…"
                        });
                    });
                    return;
                };

                let (width, height) = self
                    .renderer
                    .as_ref()
                    .map(|r| (r.width(), r.height()))
                    .unwrap_or((1, 1));
                let image_size = egui::vec2(width as f32, height as f32);
                let available = ui.available_rect_before_wrap();
                let scale = (available.width() / image_size.x)
                    .min(available.height() / image_size.y)
                    .max(0.01);
                let rect = egui::Rect::from_center_size(available.center(), image_size * scale);
                let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
                ui.painter().image(
                    id,
                    rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
                if self.first_person || self.tool == EditTool::CutPipe {
                    paint_crosshair(ui.painter(), rect.center());
                }

                let dt = ctx.input(|i| i.stable_dt as f64).clamp(1.0 / 240.0, 0.1);
                let look_delta = std::mem::take(&mut self.raw_look);
                let editing = !matches!(self.tool, EditTool::Off | EditTool::CutPipe)
                    && self.animation.is_none();
                let movement = if self.player.is_some() {
                    Movement::Walk
                } else {
                    Movement::Fly {
                        dt,
                        speed: self.fly_speed,
                    }
                };
                let looked = camera::apply_input(
                    &mut self.camera,
                    &response,
                    movement,
                    self.first_person,
                    look_delta,
                    editing,
                );
                let walked = self.walk(ctx, dt);
                if walked || (self.player.is_some() && self.needs_rebuild) {
                    // Keep gravity advancing even when live rendering is paused
                    // or the scene rebuild deferred this physics step.
                    ctx.request_repaint();
                }
                if looked || walked {
                    self.camera_dirty = true;
                    self.maybe_recenter_world();
                }
                if let Some(demo) = self.animation.as_ref() {
                    if demo.overlay && !demo.last_dirty_cells.is_empty() {
                        paint_dirty_bricks(
                            ui.painter(),
                            rect,
                            &self.last_camera,
                            &demo.last_dirty_cells,
                            self.renderer.as_ref(),
                        );
                    }
                }
                if self.first_person && !self.mouse_look && response.drag_stopped() {
                    // Pointer lock is unavailable; keep the invisible pointer in
                    // the viewport for the next drag or edit click.
                    self.centre_pointer();
                }

                if matches!(self.tool, EditTool::Off | EditTool::CutPipe) {
                    self.next_spray = None;
                    return;
                }
                if let Some(pos) = viewport_brush_position(
                    &response,
                    &mut self.next_spray,
                    Instant::now(),
                    editing,
                    self.first_person,
                ) {
                    self.place_viewport_edit(rect, pos, width, height);
                }
            });
    }

    fn walk(&mut self, ctx: &egui::Context, dt: f64) -> bool {
        if self.needs_rebuild {
            return false;
        }
        let Some(player) = self.player.as_mut() else {
            return false;
        };
        let axes = ctx.input(|i| {
            let axis = |negative, positive| {
                f64::from(i.key_down(positive)) - f64::from(i.key_down(negative))
            };
            [
                axis(egui::Key::S, egui::Key::W),
                axis(egui::Key::A, egui::Key::D),
            ]
        });
        let published = self
            .renderer
            .as_ref()
            .and_then(Renderer::clipmap_published_revision);
        let scene = published
            .as_ref()
            .map_or(&self.scene, |revision| &revision.scene);
        let pipe = (self.tool == EditTool::CutPipe)
            .then(|| CutPipe::from_camera(&self.camera.to_camera(), true));
        let translation = player.advance_with_pipe(
            self.camera.eye(),
            self.camera.yaw,
            axes,
            std::mem::take(&mut self.jump_requested),
            dt,
            scene,
            pipe,
        );
        self.camera.target += translation;
        translation != Vec3::ZERO
    }

    fn place_viewport_edit(&mut self, rect: egui::Rect, pos: egui::Pos2, width: u32, height: u32) {
        let Some(op) = self.tool.op(self.brush * (self.brush_smoothness / 100.0)) else {
            return;
        };
        let (px, py) = if self.first_person {
            (width as usize / 2, height as usize / 2)
        } else {
            let u = (pos.x - rect.min.x) / rect.width();
            let v = (pos.y - rect.min.y) / rect.height();
            (
                ((u as f64 * width as f64) as usize).min(width as usize - 1),
                ((v as f64 * height as f64) as usize).min(height as usize - 1),
            )
        };
        self.place_brush_pixel(px, py, width, height, op);
    }

    /// World-space stamp list for the deterministic held brush: the ground point
    /// under the centre pixel at the first stamp, then 0.5 m steps along the walk.
    ///
    /// Both configurations then author the same edits in the same order, so
    /// their held-brush numbers compare like for like.
    fn fixed_brush_plan(&self) -> FixedBrush {
        let (width, height) = self.output.dims();
        let camera = self.last_camera;
        let ray = camera.ray(0.5, 0.5, width as f64 / height as f64);
        let hit = if ray.dir.y.abs() > 1e-6 {
            let t = (WORLD_SURFACE_Y - camera.eye.y) / ray.dir.y;
            (t.is_finite() && t > 0.0).then(|| camera.eye + ray.dir * t)
        } else {
            None
        };
        let origin = hit.unwrap_or_else(|| camera.eye + ray.dir * 5.0);
        let horizontal = Vec3::new(ray.dir.x, 0.0, ray.dir.z).normalize_or_zero();
        let dir = if horizontal.length() < 1e-9 {
            Vec3::Z
        } else {
            horizontal
        };
        let every = std::env::var("SDF_BRUSH_EVERY")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(6);
        let limit = std::env::var("SDF_BRUSH_STAMPS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(20);
        FixedBrush {
            origin,
            dir,
            next: 0,
            every,
            limit,
        }
    }

    fn place_brush_pixel(&mut self, px: usize, py: usize, width: u32, height: u32, op: EditOp) {
        let stamp = self.begin_edit_stamp(brush_stamp_name(op));
        let started = Instant::now();
        let depth = self.renderer.as_ref().and_then(|r| r.depth_at(px, py));
        let pick = started.elapsed();
        let mut authored = None;
        if let Some(depth) = depth {
            let started = Instant::now();
            let ray = self.last_camera.ray(
                (px as f64 + 0.5) / width as f64,
                (py as f64 + 0.5) / height as f64,
                width as f64 / height as f64,
            );
            let centre = ray.at(f64::from(depth));
            self.apply_sphere_stamp(stamp, op, centre, self.brush);
            self.window.request_redraw();
            authored = Some(started.elapsed());
        } else {
            self.note_edit_queued(stamp, None);
            self.status = "edit: the brush ray missed".to_string();
        }
        if self.trace.is_some() {
            self.brush_trace = Some((pick, authored));
        }
    }

    /// Author a stamp at a world position without a depth pick, for the fixed
    /// held-brush sequence.
    fn stamp_edit_at(&mut self, centre: Vec3) {
        let stamp = self.begin_edit_stamp("fixed");
        self.apply_sphere_stamp(stamp, EditOp::Union, centre, self.brush);
        self.window.request_redraw();
    }

    fn apply_sphere_stamp(&mut self, stamp: u64, op: EditOp, centre: Vec3, radius: f64) {
        if !self.can_stream_edits() || self.animation.is_some() {
            let revision = self.apply_edit(op, centre, radius);
            self.note_edit_queued(stamp, revision);
            return;
        }
        // Store each stamp as its own undo command. Freezing their shared
        // revision waits only for the previous authored edit to publish.
        self.author_sphere(op, centre, radius);
        self.pending_brush_stamps.push(stamp);
        if !self.authored_edit_in_flight() {
            self.flush_brush_batch();
        }
    }

    /// Record one edit-pipeline event.
    fn write_edit_event(&mut self, event: EditEvent) {
        write_trace_event(&mut self.edit_trace, event);
    }

    /// Count and timestamp one edit attempt (a brush stamp or a scripted edit).
    fn begin_edit_stamp(&mut self, note: &'static str) -> u64 {
        self.stamp_seq = self.stamp_seq.wrapping_add(1);
        let stamp = self.stamp_seq;
        if self.edit_trace.is_some() {
            self.write_edit_event(EditEvent {
                event: "stamp",
                frame: self.frame_index,
                stamp: Some(stamp),
                note,
                ..Default::default()
            });
        }
        stamp
    }

    /// Record that a stamp's revision was accepted by the stream queue.
    fn note_edit_queued(&mut self, stamp: u64, revision: Option<u64>) {
        if self.edit_trace.is_none() {
            return;
        }
        self.write_edit_event(EditEvent {
            event: "queued",
            frame: self.frame_index,
            stamp: Some(stamp),
            revision,
            note: if revision.is_some() {
                "accepted"
            } else {
                "rebuild"
            },
            ..Default::default()
        });
    }

    /// Write a finished GPU span batch as JSON lines.
    fn write_gpu_spans(&mut self, spans: Vec<sdf_gpu::GpuSpan>) {
        let Some(writer) = self.gpu_span_trace.as_mut() else {
            return;
        };
        use std::io::Write as _;
        for span in spans {
            let level = span
                .kind
                .level()
                .map(|level| level.to_string())
                .unwrap_or_else(|| "null".to_string());
            let line = format!(
                "{{\"frame\":{},\"revision\":{},\"kind\":\"{}\",\"level\":{},\
                 \"start_ns\":{},\"duration_ns\":{},\"jobs\":{}}}",
                span.frame,
                span.revision,
                span.kind.label(),
                level,
                span.start_ns,
                span.duration_ns,
                span.jobs,
            );
            if let Err(error) = writeln!(writer, "{line}") {
                eprintln!("GPU span log write failed: {error}");
                self.gpu_span_trace = None;
                return;
            }
        }
    }

    fn hud(&mut self, ctx: &egui::Context) {
        let avg = self.average_ms();
        let fps = if avg > 0.0 { 1000.0 / avg } else { 0.0 };
        let details = self
            .renderer
            .as_ref()
            .map(|r| r.details())
            .unwrap_or_else(|| "—".to_string());
        let build_ms = self.renderer.as_ref().map(|r| r.build_ms()).unwrap_or(0.0);
        let (width, height) = self.output.dims();
        let eye = self.camera.eye();
        let mode = if self.backend == Backend::Brickmap {
            format!(" · {}", self.brickmap_mode.short())
        } else {
            String::new()
        };

        egui::Window::new("Performance")
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -12.0))
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                // One line per metric: the HUD is a readout, not prose.
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                ui.monospace(format!(
                    "{} · {}{} · {}×{}",
                    self.scene_id.label(),
                    self.backend.short(),
                    mode,
                    width,
                    height
                ));
                if self.pipelined {
                    ui.monospace(format!("render submit {:.2} ms last · {avg:.2} ms avg", self.last_ms));
                } else {
                    ui.monospace(format!("last  {:>8.2} ms", self.last_ms));
                    ui.monospace(format!(
                        "avg   {:>8.2} ms  ({fps:>5.1} fps, n={})",
                        avg,
                        self.history.len()
                    ));
                }
                ui.monospace(format!("build {:>8.2} ms", build_ms));
                if let Some(last) = self.last_edit {
                    ui.monospace(format!(
                        "edits {} (last {} r={:.2} at {:.1}, {:.1}, {:.1})",
                        self.session.len(),
                        brush_stamp_name(last.op),
                        last.radius,
                        last.centre.x,
                        last.centre.y,
                        last.centre.z
                    ));
                } else if !self.session.is_empty() {
                    ui.monospace(format!("edits {} (no brush yet)", self.session.len()));
                }
                if let Some(revision) = self
                    .renderer
                    .as_ref()
                    .and_then(|renderer| renderer.clipmap_revision())
                {
                    ui.monospace(format!("live revision {revision}"));
                }
                let failure = self.edit_failed.clone().or_else(|| {
                    self.renderer
                        .as_ref()
                        .and_then(|renderer| renderer.clipmap_edit_failed())
                        .map(str::to_string)
                });
                if let Some(error) = failure {
                    ui.colored_label(
                        egui::Color32::from_rgb(235, 160, 90),
                        format!("live edit failed: {error}"),
                    );
                }
                ui.monospace(format!(
                    "{} primitives · {} nodes · L {:.2}",
                    self.scene.primitive_count(),
                    self.scene.node_count(),
                    self.scene.lipschitz()
                ));
                ui.monospace(format!(
                    "tape  {} instr · {} regs",
                    self.tape.instruction_count(),
                    self.tape.register_count()
                ));
                ui.monospace(details);
                if let Some(stats) = self
                    .renderer
                    .as_ref()
                    .and_then(|renderer| renderer.clipmap_stats())
                {
                    ui.separator();
                    ui.monospace(format!(
                        "clipmap occupancy {:.1}% · {} / {} slots · {} levels",
                        stats.occupancy() * 100.0,
                        stats.total_slots,
                        stats.atlas_capacity,
                        stats.levels
                    ));
                    ui.monospace(format!(
                        "normals {} · {:.0} MiB atlas",
                        stats.normals.short(),
                        stats.normal_atlas_bytes as f64 / (1024.0 * 1024.0)
                    ));
                    ui.add(
                        egui::ProgressBar::new(stats.occupancy() as f32)
                            .desired_width(260.0)
                            .text(format!("atlas {:.1}%", stats.occupancy() * 100.0)),
                    );
                    let mut row = String::new();
                    if stats.detail_patches > 0 {
                        ui.label(format!("selective detail  {} pinned patches · {} fine bricks", stats.detail_patches, stats.detail_slots));
                    }
                    for (level, slots) in stats.level_slots.iter().enumerate() {
                        row.push_str(&format!("L{level} {slots:>6}  "));
                        if level % 3 == 2 {
                            ui.monospace(std::mem::take(&mut row));
                        }
                    }
                    if !row.is_empty() {
                        ui.monospace(row);
                    }
                    if let Some((stream, pending)) = self
                        .renderer
                        .as_ref()
                        .and_then(|renderer| renderer.clipmap_stream_stats())
                    {
                        ui.monospace(format!(
                            "stream  {} recenters · {} baked · {} retired · {pending} pending · {} skipped · bias {:.2}",
                            stream.updates,
                            stream.baked,
                            stream.retired,
                            stream.skipped,
                            self.focus_bias
                        ));
                    } else {
                        ui.monospace(
                            "stream  off · rebuild with SDF_CLIPMAP_STREAM=1 to follow the camera",
                        );
                    }
                }
                if let Some(demo) = self.animation.as_ref() {
                    ui.separator();
                    ui.monospace(format!(
                        "animate  {} · {} object(s) · t {:.2}s · {}",
                        demo.scenario.name(),
                        demo.objects(),
                        demo.time,
                        if demo.playing { "playing" } else { "paused" }
                    ));
                    ui.monospace(format!(
                        "geometry age {:.1} ms · publication {:.1}/s · {} publications · {} rebase(s)",
                        demo.geometry_age_ms(),
                        demo.publication_rate_hz(),
                        demo.publications,
                        demo.rebases
                    ));
                    let pending = self
                        .renderer
                        .as_ref()
                        .and_then(|renderer| renderer.clipmap_stream_stats())
                        .map(|(_, pending)| pending)
                        .unwrap_or(0);
                    ui.monospace(format!(
                        "dirty bricks {} last · {} pending · {} in flight",
                        demo.last_dirty_total,
                        pending,
                        demo.is_in_flight()
                    ));
                    if demo.queue_rejections > 0 {
                        ui.colored_label(
                            egui::Color32::from_rgb(235, 160, 90),
                            format!("animation queue rejected {} target(s)", demo.queue_rejections),
                        );
                    }
                }
                ui.monospace(format!(
                    "eye  {:.2} {:.2} {:.2} · d {:.2}",
                    eye.x, eye.y, eye.z, self.camera.distance
                ));
            });
    }

    fn ui(&mut self, ctx: &egui::Context) {
        self.top_panel(ctx);
        self.viewport(ctx);
        if self.show_perf {
            self.hud(ctx);
        }
    }

    fn begin_capture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        clipped: &[egui::ClippedPrimitive],
        screen: &ScreenDescriptor,
    ) -> Result<Capture, String> {
        let width = self.config.width;
        let height = self.config.height;
        let bytes_per_row = (width * 4 + 255) & !255;

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("snapshot-color"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("snapshot-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.04,
                                g: 0.05,
                                b: 0.08,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                })
                .forget_lifetime();
            self.egui_renderer.render(&mut pass, clipped, screen);
        }

        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snapshot-readback"),
            size: u64::from(bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        Ok(Capture {
            _texture: texture,
            buffer,
            width,
            height,
            bytes_per_row,
        })
    }

    fn finish_capture(&mut self, capture: Capture) {
        let slice = capture.buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        if let Err(e) = self.device.poll(wgpu::PollType::Wait) {
            self.status = format!("snapshot poll failed: {e:?}");
            return;
        }
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                self.status = format!("snapshot map failed: {e:?}");
                return;
            }
            Err(e) => {
                self.status = format!("snapshot channel failed: {e}");
                return;
            }
        }

        let data = slice.get_mapped_range();
        let is_bgra = matches!(
            self.config.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let rgb = readback_to_rgb(
            capture.width,
            capture.height,
            capture.bytes_per_row,
            is_bgra,
            &data,
        );
        drop(data);
        capture.buffer.unmap();

        let mut ppm = Vec::with_capacity(rgb.len() + 32);
        ppm.extend_from_slice(
            format!("P6\n{} {}\n255\n", capture.width, capture.height).as_bytes(),
        );
        ppm.extend_from_slice(&rgb);

        if let Some(parent) = self.snapshot_path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = fs::create_dir_all(parent) {
                    self.status = format!("snapshot mkdir failed: {e}");
                    return;
                }
            }
        }
        match fs::write(&self.snapshot_path, ppm) {
            Ok(()) => {
                self.status = format!("UI snapshot saved: {}", self.snapshot_path.display());
                log::info!("UI snapshot saved: {}", self.snapshot_path.display());
            }
            Err(e) => self.status = format!("snapshot write failed: {e}"),
        }
        self.egui_ctx.request_repaint();
    }

    fn render_frame(&mut self) -> Result<(), wgpu::SurfaceError> {
        let mut trace = self.trace.as_mut().map(ViewerTrace::begin);
        let result = self.render_frame_inner(trace.as_mut());
        if let (Some(writer), Some(trace)) = (self.trace.as_mut(), trace) {
            if let Err(error) = writer.write(trace) {
                eprintln!("viewer trace write failed: {error}");
                self.trace = None;
            }
        }
        result
    }

    fn render_frame_inner(
        &mut self,
        mut trace: Option<&mut FrameTrace>,
    ) -> Result<(), wgpu::SurfaceError> {
        let previous_image = self.trace.as_ref().and_then(|trace| trace.image);
        if let Some(trace) = trace.as_deref_mut() {
            trace.surface_size = [self.config.width, self.config.height];
            trace.stream_budget = self.stream_budget;
            trace.stream_plan_budget_ms = self.stream_plan_budget_ms;
            trace.stream_focus_step = self.stream_focus_step;
            trace.pipelined = self.pipelined;
        }
        if self
            .pending_gpu_frame
            .as_ref()
            .is_some_and(|pending| pending.timed_out)
        {
            // A timed-out wait gets retried before doing more update work.
            self.wait_for_previous_frame(trace.as_deref_mut())?;
        }

        // Live scripted edits: the same `apply_edit` path a viewport click uses,
        // but at a frame after the renderer has been built.
        if self.autopilot_brush
            && self.fixed_brush.is_none()
            && std::env::var("SDF_BRUSH_FIXED").as_deref() == Ok("1")
            && self.frame_index >= 15
        {
            self.fixed_brush = Some(self.fixed_brush_plan());
        }
        if self.scripted_frame == Some(self.frame_index) {
            for (op, centre, radius) in std::mem::take(&mut self.scripted_edits) {
                let stamp = self.begin_edit_stamp(brush_stamp_name(op));
                self.apply_sphere_stamp(stamp, op, centre, radius);
            }
        }
        if self.undo_frame == Some(self.frame_index) {
            let stamp = self.begin_edit_stamp("undo");
            let revision = self.undo_edit();
            self.note_edit_queued(stamp, revision);
        }
        let raw_input = self.egui_state.take_egui_input(self.window.as_ref());
        // Clone the context handle so the UI closure can borrow `self` mutably.
        let egui_ctx = self.egui_ctx.clone();
        let full_output = egui_ctx.run(raw_input, |ctx| self.ui(ctx));

        if self.frame_index >= 8 {
            if let Some(offset) = self.autopilot_teleport.take() {
                self.camera.target += offset;
                self.camera_dirty = true;
                if let Some(trace) = trace.as_deref_mut() {
                    trace.scenario = "teleport";
                }
            }
        }
        if let Some(speed) = self.autopilot {
            let moving = self
                .autopilot_stop
                .is_none_or(|stop| self.frame_index < stop);
            let returning = self.autopilot_return
                && self.autopilot_stop.is_some_and(|stop| {
                    let start = stop.saturating_add(30);
                    (start..start.saturating_add(stop)).contains(&self.frame_index)
                });
            if moving || returning {
                let speed = if returning && !self.autopilot_look_back {
                    -speed
                } else {
                    speed
                };
                if self.autopilot_level {
                    let forward = self.camera.forward();
                    self.camera.target +=
                        Vec3::new(forward.x, 0.0, forward.z).normalize() * (speed / 60.0);
                } else {
                    self.camera.translate(speed / 60.0, 0.0, 0.0);
                }
                if self.autopilot_brush {
                    if self.fixed_brush.is_some() {
                        let ready = self.fixed_brush.as_ref().is_some_and(|brush| {
                            self.frame_index >= 15
                                && (self.frame_index - 15) % brush.every == 0
                                && brush.next < brush.limit
                        });
                        if ready {
                            let centre = {
                                let brush = self.fixed_brush.as_ref().expect("fixed brush");
                                brush.origin + brush.dir * (0.5 * brush.next as f64)
                            };
                            if let Some(brush) = self.fixed_brush.as_mut() {
                                brush.next += 1;
                            }
                            self.stamp_edit_at(centre);
                        }
                    } else {
                        let now = Instant::now();
                        if self.frame_index >= 15
                            && self.next_autopilot_spray.is_none_or(|next| now >= next)
                        {
                            self.next_autopilot_spray = Some(now + SPRAY_INTERVAL);
                            let (width, height) = self.output.dims();
                            self.place_brush_pixel(
                                width as usize / 2,
                                height as usize / 2,
                                width,
                                height,
                                EditOp::Union,
                            );
                        }
                    }
                }
                self.camera_dirty = true;
            } else if self.autopilot_look_back && self.autopilot_stop == Some(self.frame_index) {
                let eye = self.camera.eye();
                let forward = self.camera.forward();
                let behind = Vec3::new(-forward.x, forward.y, -forward.z);
                self.camera
                    .look_from(eye, eye + behind * self.camera.distance);
                self.camera_dirty = true;
            }
        }
        if let Some((pick, authored)) = self.brush_trace.take() {
            if let Some(trace) = trace.as_deref_mut() {
                trace.brush_pick_us = Some(pick.as_micros());
                trace.brush_authored_us = authored.map(|time| time.as_micros());
            }
        }
        // A queued scenario change waits for the previous removals to drain, so
        // the new movers never share a conservative transaction with them.
        if self.animation.is_none() {
            if let Some(scenario) = self.animation_pending {
                if !self.stream_working
                    && self
                        .renderer
                        .as_ref()
                        .is_some_and(|renderer| renderer.clipmap_edit_failed().is_none())
                {
                    self.animation_pending = None;
                    self.start_animation(scenario);
                }
            }
        }
        let frame_at = Instant::now();
        let animation_dt = frame_at
            .duration_since(self.animation_frame_at)
            .as_secs_f64();
        self.animation_frame_at = frame_at;
        if let Some(demo) = self.animation.as_mut() {
            demo.advance(animation_dt);
            if let Some(trace) = trace.as_deref_mut() {
                trace.scenario = demo.scenario.name();
                trace.animation_clock = Some(trace.at(frame_at));
                trace.animation_time = Some(demo.time);
                trace.desired_sequence = Some(demo.desired_sequence());
            }
            if demo.follow_camera && !demo.is_stopping() {
                let camera = demo.camera();
                if self.camera.apply_scripted_sample(camera) {
                    self.camera_dirty = true;
                }
            }
        }
        if !self.has_fixed_cake_clipmap()
            && self
                .renderer
                .as_ref()
                .is_some_and(|renderer| renderer.clipmap_needs_camera_rebuild(self.camera.eye()))
        {
            self.needs_rebuild = true;
        }
        if self.needs_rebuild {
            self.needs_rebuild = false;
            let rebuild_start = trace.as_ref().map(|trace| trace.now());
            self.rebuild_renderer();
            if let Some(trace) = trace.as_deref_mut() {
                trace.rebuild_us = rebuild_start.map(|start| trace.now() - start);
            }
        } else if !self.authored_edit_in_flight() {
            self.flush_brush_batch();
        }
        if let Some(demo) = self.animation.as_mut() {
            let prepare_start = trace.as_ref().map(|trace| trace.now());
            let prepared_ahead = demo.is_in_flight();
            let prepared = demo.prepare();
            if let Some(trace) = trace.as_deref_mut() {
                trace.prepare_us = prepare_start.map(|start| trace.now() - start);
            }
            if let Some(revision) = prepared {
                let revision_number = revision.number;
                self.revision_generation = self.revision_generation.max(revision.number);
                let queued = self
                    .renderer
                    .as_mut()
                    .is_some_and(|renderer| renderer.queue_revision(revision));
                if queued {
                    if let Some(trace) = trace.as_deref_mut() {
                        trace.queued_us = Some(trace.now());
                        trace.queued_revision = Some(revision_number);
                        trace.queued_cutter_sequence = demo.queued_cutter_sequence();
                    }
                    self.stream_working = true;
                    self.render_needed = true;
                } else {
                    if prepared_ahead {
                        demo.on_ahead_rejected();
                    } else {
                        demo.on_queue_rejected();
                    }
                    self.status = "animation queue unavailable · retrying target".to_string();
                    self.stream_working = true;
                    self.render_needed = true;
                }
            }
        }
        if self
            .animation
            .as_ref()
            .is_some_and(AnimationDemo::is_stopped)
        {
            self.animation = None;
            if let Some(renderer) = self.renderer.as_mut() {
                renderer.set_edit_plan_chunk(sdf_core::clipmap_stream::MAX_EDIT_PLAN_CHUNK);
            }
            self.scene_dirty = true;
            self.status = "animation stopped".to_string();
        }
        // The previous frame was submitted after its classifier batch on
        // the same queue. Collect an outstanding batch after the existing
        // frame fence so work that completes during the wait can publish
        // before this redraw's trace.
        if self
            .renderer
            .as_ref()
            .is_some_and(Renderer::classifier_batch_in_flight)
        {
            self.wait_for_previous_frame(trace.as_deref_mut())?;
        }
        if let Some(renderer) = self.renderer.as_ref() {
            let revision = renderer.clipmap_revision().unwrap_or(0);
            renderer.begin_gpu_frame(self.frame_index, revision);
            if let Some(trace) = trace.as_deref_mut() {
                trace.gpu_frame = Some(self.frame_index);
            }
        }
        if self.backend == Backend::Clipmap {
            let eye = self.camera.eye();
            let forward = (self.camera.target - eye).normalize_or_zero();
            let budget = self.stream_budget;
            if let Some(renderer) = self.renderer.as_mut() {
                let stream_start = trace.as_ref().map(|trace| trace.now());
                let result = renderer.clipmap_stream_step(eye, forward, self.camera.fov_y, budget);
                if let (Some(trace), Some(result)) = (trace.as_deref_mut(), result.as_ref()) {
                    trace.stream_start = stream_start;
                    trace.stream_end = Some(trace.now());
                    trace.stream = result.as_ref().ok().map(Into::into);
                    trace.stream_error = result.is_err();
                    if let Ok(step) = result {
                        trace.stream_plan_budget_ms = step.plan_budget_ms;
                        trace.classifier_submitted = step.classifier_submitted;
                        trace.classifier_completed = step.classifier_completed;
                    }
                    trace.requested_focus_offset = result
                        .as_ref()
                        .ok()
                        .map(|step| (step.requested_focus - eye).length());
                }
                match result {
                    Some(Ok(step)) => {
                        record_edit_step(&mut self.edit_trace, self.frame_index, &step);
                        if step.planned > 0 || step.detail_baked > 0 || step.published.is_some() {
                            self.render_needed = true;
                        }
                        if let Some(reason) = &step.failed {
                            // The stream kept the published revision. An
                            // animation target is rebased on that publication so
                            // the next admission diffs published-to-latest; a
                            // static interactive edit falls back to a rebuild.
                            self.edit_failed = Some(reason.clone());
                            self.stream_working = false;
                            if self.animation.is_some() {
                                renderer.discard_queued_edits();
                            }
                            let restored = if let Some(demo) = self.animation.as_mut() {
                                let published = renderer.clipmap_published_revision();
                                demo.on_failure(published.as_deref())
                            } else {
                                false
                            };
                            if restored {
                                renderer.clear_clipmap_failure();
                                self.status =
                                    format!("animation target rejected: {reason} · rebased");
                            } else {
                                self.status = format!("live edit failed: {reason} · resyncing");
                                self.needs_rebuild = true;
                            }
                        } else if step.stream.skipped > self.last_stream_skipped {
                            self.status = format!(
                                "stream catching up · edge band over the {}k cap · retrying incrementally",
                                self.stream_max_edge / 1000
                            );
                        } else if step.focus_lag > 4.0 {
                            self.status = format!(
                                "stream catching up · {:.0} m behind · {:.0} ms last update",
                                step.focus_lag,
                                step.recenter_ms + step.plan_ms + step.bake_ms
                            );
                        }
                        if let Some(published) = &step.published {
                            if let Some(demo) = self.animation.as_mut() {
                                demo.observe_published(published);
                            }
                            if self.animation.is_some() {
                                let eye = self.camera.eye();
                                let forward = (self.camera.target - eye).normalize_or_zero();
                                renderer.prefetch_queued_edit(eye, forward, self.camera.fov_y);
                            }
                        }
                        self.last_stream_skipped = step.stream.skipped;
                        if let Some(published) = &step.published {
                            let stream = step.stream;
                            self.status = format!(
                                "streaming · revision {} · {} rebaked · {} reused · {} retired · {} pending · {} levels",
                                published.revision,
                                stream.rebaked,
                                stream.reused,
                                stream.retired,
                                step.pending,
                                published.dirty_count(),
                            );
                        }
                        // Keep pumping even in on-demand mode while any edit or
                        // recenter work is still queued.
                        let working = step.pending_work
                            || step.pending > 0
                            || step.camera_pending
                            || step.queued_revisions > 0
                            || step.detail_remaining > 0
                            || !self.pending_brush_stamps.is_empty();
                        if working {
                            self.stream_working = true;
                            self.render_needed = true;
                            self.egui_ctx.request_repaint();
                        } else {
                            self.stream_working = false;
                        }
                    }
                    Some(Err(error)) => {
                        self.status = format!("stream: {error}");
                        self.stream_working = false;
                        if !self.pending_brush_stamps.is_empty() {
                            self.needs_rebuild = true;
                            self.window.request_redraw();
                        }
                    }
                    None => self.stream_working = false,
                }
            }
        }
        // The update can run while the previous image is in flight. Its GPU
        // writes use the same queue and follow that image's trace and blit.
        // Finish the previous frame before submitting another scene trace.
        self.wait_for_previous_frame(trace.as_deref_mut())?;
        if self.live || self.render_needed || self.camera_dirty || self.stream_working {
            self.render_scene(trace.as_deref_mut());
            let spans = self
                .renderer
                .as_ref()
                .map(|renderer| renderer.poll_gpu_spans())
                .unwrap_or_default();
            self.write_gpu_spans(spans);
            self.render_needed = false;
            self.camera_dirty = false;
            if !self.live {
                // One extra UI frame so the HUD shows the timing of the frame just
                // rendered; that frame does not render again (no flags set).
                self.egui_ctx.request_repaint();
            }
        }

        self.egui_state
            .handle_platform_output(self.window.as_ref(), full_output.platform_output);
        let clipped = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen = ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };

        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("egui"),
            });
        let user_cmds = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &clipped,
            &screen,
        );

        // egui needs a couple of frames to settle panel auto-sizing; capturing on
        // frame 0 can clip rows that appear on later frames.
        let can_capture = self.frame_index >= self.snapshot_frame;
        let capture = if self.capture_requested && can_capture {
            self.capture_requested = false;
            match self.begin_capture(&mut encoder, &clipped, &screen) {
                Ok(capture) => Some(capture),
                Err(e) => {
                    log::error!("snapshot: {e}");
                    self.status = format!("snapshot failed: {e}");
                    None
                }
            }
        } else {
            None
        };

        if let Some(trace) = trace.as_deref_mut() {
            trace.acquire_start = Some(trace.now());
        }
        let frame = self.surface.get_current_texture();
        if let Some(trace) = trace.as_deref_mut() {
            trace.acquire_end = Some(trace.now());
            trace.surface_status = match &frame {
                Ok(_) => "ok",
                Err(wgpu::SurfaceError::Timeout) => "timeout",
                Err(wgpu::SurfaceError::Outdated) => "outdated",
                Err(wgpu::SurfaceError::Lost) => "lost",
                Err(wgpu::SurfaceError::OutOfMemory) => "out_of_memory",
                Err(wgpu::SurfaceError::Other) => "other",
            };
        }
        let frame = match frame {
            Ok(frame) => frame,
            Err(error) => {
                if self.pipelined {
                    // A trace may already be queued. Preserve the one-frame
                    // limit even when there is no compositor submission.
                    self.pending_gpu_frame = Some(PendingGpuFrame {
                        submission: self.queue.submit([]),
                        trace_frame: trace.as_ref().map(|trace| trace.frame),
                        timed_out: false,
                    });
                }
                return Err(error);
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.04,
                                g: 0.05,
                                b: 0.08,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                })
                .forget_lifetime();
            self.egui_renderer.render(&mut pass, &clipped, &screen);
        }

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.window.pre_present_notify();
        let submission = self.queue.submit(
            user_cmds
                .into_iter()
                .chain(std::iter::once(encoder.finish())),
        );
        if let Some(trace) = trace.as_deref_mut() {
            trace.compositor_submitted = Some(trace.now());
        }
        if self.pipelined {
            self.pending_gpu_frame = Some(PendingGpuFrame {
                submission,
                trace_frame: trace.as_ref().map(|trace| trace.frame),
                timed_out: false,
            });
        }
        if let Some(trace) = trace.as_deref_mut() {
            trace.present_call = Some(trace.now());
        }
        frame.present();
        // Egui composed the old texture if it built its viewport before a
        // rebuild during this redraw. Attribute the submitted image by texture
        // id, or leave it empty when this frame only painted UI.
        let presented_image = {
            let current = self.trace.as_ref().and_then(|trace| trace.image);
            let retired = previous_image.filter(|image| Some(image.texture) != self.texture_id);
            current.into_iter().chain(retired).find(|image| {
                clipped.iter().any(|primitive| {
                    matches!(&primitive.primitive, egui::epaint::Primitive::Mesh(mesh)
                        if mesh.texture_id == image.texture)
                })
            })
        };
        if let Some(trace) = trace.as_deref_mut() {
            trace.present_submitted = Some(trace.now());
            trace.present_image = presented_image;
        }
        let background_submission = self
            .renderer
            .as_mut()
            .and_then(Renderer::submit_background_streaming);
        if let (Some(trace), Some(submission)) = (trace, background_submission) {
            trace.classifier_submitted = Some(submission);
        }
        // The first presented image showing a new revision is the edit's
        // visible latency endpoint. Recorded even without a frame trace, where
        // the last rendered revision stands in for the attributed image.
        let presented_revision = presented_image
            .and_then(|image| image.revision)
            .or_else(|| {
                self.trace
                    .is_none()
                    .then_some(self.last_rendered_revision)
                    .filter(|revision| *revision > 0)
            });
        if let Some(revision) = presented_revision {
            if revision > self.last_presented_revision {
                self.last_presented_revision = revision;
                write_trace_event(
                    &mut self.edit_trace,
                    EditEvent {
                        event: "present",
                        frame: self.frame_index,
                        revision: Some(revision),
                        note: "first",
                        ..Default::default()
                    },
                );
            }
        }

        // The previous renderer's texture was retired after this frame's egui
        // pass referenced it, so it is safe to drop now.
        for id in self.retired_textures.drain(..) {
            self.egui_renderer.free_texture(&id);
        }

        if let Some(capture) = capture {
            self.finish_capture(capture);
        }
        if self.capture_requested {
            self.egui_ctx.request_repaint();
        }
        self.frame_index = self.frame_index.saturating_add(1);
        Ok(())
    }

    fn wait_for_previous_frame(
        &mut self,
        trace: Option<&mut FrameTrace>,
    ) -> Result<(), wgpu::SurfaceError> {
        let Some(mut pending) = self.pending_gpu_frame.take() else {
            return Ok(());
        };
        let start = trace.as_ref().map(|trace| trace.now());
        let result = self.device.poll(wgpu::PollType::WaitForSubmissionIndex(
            pending.submission.clone(),
        ));
        if let Some(trace) = trace {
            let observed = trace.now();
            trace.prior_wait_us = start.map(|start| observed - start);
            trace.prior_gpu_frame = pending.trace_frame;
            trace.prior_gpu_completion_observed = result.is_ok().then_some(observed);
        }
        if let Err(error) = result {
            self.status = format!("previous GPU frame wait failed: {error}");
            pending.timed_out = true;
            self.pending_gpu_frame = Some(pending);
            return Err(wgpu::SurfaceError::Timeout);
        }
        Ok(())
    }
}

fn viewport_brush_position(
    response: &egui::Response,
    next_spray: &mut Option<Instant>,
    now: Instant,
    can_repeat: bool,
    first_person: bool,
) -> Option<egui::Pos2> {
    let rect = response.rect;
    let primary = egui::PointerButton::Primary;
    let (press, held, cursor) = response.ctx.input(|input| {
        // The adapter can report an unfocused initial state before delivering
        // a focus event. A real focus loss still cancels the stroke.
        if input
            .events
            .iter()
            .any(|event| matches!(event, egui::Event::WindowFocused(false)))
        {
            return (None, false, None);
        }
        let press = input.events.iter().rev().find_map(|event| match event {
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers,
            } => Some((*pos, modifiers.shift)),
            _ => None,
        });
        let held = input.pointer.primary_down() && !input.modifiers.shift;
        (press, held, input.pointer.hover_pos())
    });

    // A short press and release can arrive in the same egui frame.
    // In that case clicked_by still identifies the press owner.
    if let Some((pos, false)) = press.filter(|(pos, _)| {
        rect.contains(*pos)
            && (response.is_pointer_button_down_on() || response.clicked_by(primary))
    }) {
        *next_spray = (held && can_repeat).then_some(now + SPRAY_INTERVAL);
        Some(pos)
    } else if !held || !can_repeat {
        *next_spray = None;
        None
    } else if next_spray.is_some_and(|next| now >= next) {
        *next_spray = Some(now + SPRAY_INTERVAL);
        cursor.filter(|pos| first_person || (rect.contains(*pos) && response.contains_pointer()))
    } else {
        None
    }
}

/// Small high-contrast crosshair at the centre of the first-person view.
/// Project a world point with the camera that produced the displayed frame.
fn project_world(camera: &sdf_core::Camera, rect: egui::Rect, point: Vec3) -> Option<egui::Pos2> {
    let forward = (camera.target - camera.eye).normalize_or_zero();
    let right = forward.cross(camera.up).normalize_or_zero();
    let up = right.cross(forward);
    let relative = point - camera.eye;
    let depth = relative.dot(forward);
    if depth <= 0.05 {
        return None;
    }
    let tan_half = (camera.fov_y * 0.5).tan();
    let width = f64::from(rect.width());
    let height = f64::from(rect.height()).max(1.0);
    let aspect = width / height;
    let x = relative.dot(right) / (depth * tan_half * aspect);
    let y = relative.dot(up) / (depth * tan_half);
    if !(-1.0..=1.0).contains(&x) || !(-1.0..=1.0).contains(&y) {
        return None;
    }
    Some(egui::pos2(
        rect.min.x + ((x + 1.0) * 0.5 * width) as f32,
        rect.min.y + ((1.0 - y) * 0.5 * height) as f32,
    ))
}

/// Tint the bricks regenerated by the last publication.
fn paint_dirty_bricks(
    painter: &egui::Painter,
    rect: egui::Rect,
    camera: &sdf_core::Camera,
    cells: &[(u32, [u32; 3])],
    renderer: Option<&Renderer>,
) {
    let Some(renderer) = renderer else {
        return;
    };
    let mut frames: [Option<(Vec3, f64)>; 9] = [None; 9];
    let color = egui::Color32::from_rgba_unmultiplied(90, 255, 130, 150);
    for (level, cell) in cells.iter().take(1024) {
        let index = *level as usize;
        if index >= frames.len() {
            continue;
        }
        let frame = *frames[index].get_or_insert_with(|| {
            renderer
                .clipmap_level_frame(index)
                .unwrap_or((Vec3::ZERO, 0.0))
        });
        if frame.1 <= 0.0 {
            continue;
        }
        let centre = frame.0
            + Vec3::new(
                (cell[0] as f64 + 0.5) * frame.1,
                (cell[1] as f64 + 0.5) * frame.1,
                (cell[2] as f64 + 0.5) * frame.1,
            );
        if let Some(point) = project_world(camera, rect, centre) {
            painter.rect_filled(
                egui::Rect::from_center_size(point, egui::vec2(3.0, 3.0)),
                0.0,
                color,
            );
        }
    }
}

fn viewer_animation_choices(on_generated_world: bool) -> Vec<AnimationScenario> {
    AnimationScenario::ALL
        .iter()
        .copied()
        .filter(|scenario| on_generated_world || !scenario.is_capsule())
        .collect()
}

fn animation_scenario_choice(
    ui: &mut egui::Ui,
    current: AnimationScenario,
    choices: &[AnimationScenario],
) -> Option<AnimationScenario> {
    let mut selected = current;
    let mut changed = false;
    egui::ComboBox::from_id_salt("animation-scenario")
        .width(150.0)
        .selected_text(current.name())
        .show_ui(ui, |ui| {
            for scenario in choices {
                if ui
                    .selectable_value(&mut selected, *scenario, scenario.name())
                    .clicked()
                {
                    changed = true;
                }
            }
        });
    changed.then_some(selected)
}

fn paint_crosshair(painter: &egui::Painter, centre: egui::Pos2) {
    const ARM: f32 = 9.0;
    const GAP: f32 = 3.0;
    let shadow = egui::Stroke::new(3.0_f32, egui::Color32::from_black_alpha(160));
    let line = egui::Stroke::new(1.5_f32, egui::Color32::from_white_alpha(230));
    for (a, b) in [
        (centre - egui::vec2(ARM, 0.0), centre - egui::vec2(GAP, 0.0)),
        (centre + egui::vec2(GAP, 0.0), centre + egui::vec2(ARM, 0.0)),
        (centre - egui::vec2(0.0, ARM), centre - egui::vec2(0.0, GAP)),
        (centre + egui::vec2(0.0, GAP), centre + egui::vec2(0.0, ARM)),
    ] {
        painter.line_segment([a, b], shadow);
        painter.line_segment([a, b], line);
    }
}

fn clipmap_coverage(scene: SceneId, streaming: bool) -> sdf_core::Coverage {
    if !streaming {
        return sdf_core::Coverage::Ring;
    }
    if let Some(world) = scenes::world(scene).filter(|_| world_pages_enabled()) {
        return sdf_core::Coverage::RingRegions(world_moving_levels(world, true));
    }
    if let Ok(value) = std::env::var("SDF_STREAM_REGION_LEVELS") {
        match value.parse::<u32>() {
            Ok(0) => return sdf_core::Coverage::Ring,
            Ok(count) => return sdf_core::Coverage::RingRegions(count),
            Err(_) => log::warn!("SDF_STREAM_REGION_LEVELS expects a nonnegative level count"),
        }
    }
    let enabled = match std::env::var("SDF_STREAM_L0_REGIONS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => scene.prefers_clipmap(),
    };
    if enabled {
        let default_levels = scenes::world(scene)
            .map(|world| world.stream_region_levels)
            .unwrap_or(1);
        let region_levels = match std::env::var("SDF_STREAM_L1_REGIONS").as_deref() {
            Ok("1") => 2,
            Ok("0") => 1,
            _ => default_levels,
        };
        sdf_core::Coverage::RingRegions(region_levels)
    } else {
        sdf_core::Coverage::Ring
    }
}

fn world_pages_enabled() -> bool {
    std::env::var("SDF_STREAM_WORLD_PAGES").as_deref() == Ok("1")
}

fn world_moving_levels(world: scenes::WorldScene, streaming: bool) -> u32 {
    if streaming && world_pages_enabled() {
        world
            .clipmap_levels
            .min(sdf_core::clipmap::WORLD_PAGE_MOVING_LEVELS)
    } else {
        world.clipmap_levels
    }
}

fn scene_fly_speed(scene: SceneId) -> Option<f64> {
    std::env::var("SDF_FLY_SPEED")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|speed| *speed > 0.0)
        .or_else(|| scenes::world(scene).map(|world| world.fly_speed))
        .or_else(|| (scene.example_name() == CAKE_WORLD_NAME).then_some(CAKE_WORLD_FLY_SPEED))
}

fn scene_id_from_env(name: &str) -> Option<SceneId> {
    if let Some(golden) = name.strip_prefix("golden:") {
        return scenes::golden_names()
            .into_iter()
            .find(|candidate| *candidate == golden)
            .map(SceneId::Golden);
    }
    if let Some(preset) = Preset::from_name(name) {
        return Some(SceneId::Preset(preset));
    }
    if matches!(name, "large_world" | "large_world_2km" | "world") {
        return Some(SceneId::LargeWorld);
    }
    if matches!(
        name,
        "fbm_world" | "fbm_world_500m" | "fbm" | "small_world" | "world_500"
    ) {
        return Some(SceneId::FbmWorld);
    }
    if let Some(example) = name.strip_prefix("example:") {
        return scenes::example_names()
            .into_iter()
            .find(|candidate| *candidate == example)
            .map(SceneId::Example);
    }
    // Bare scene names are convenient for scripts: SDF_SCENE=smooth_blob.
    scenes::example_names()
        .into_iter()
        .find(|candidate| *candidate == name)
        .map(SceneId::Example)
        .or_else(|| {
            scenes::golden_names()
                .into_iter()
                .find(|candidate| *candidate == name)
                .map(SceneId::Golden)
        })
}

/// Committed camera pose for a generated world (`SDF_WORLD_POSE=hero_air`, or
/// an index into that world's pose list).
///
/// The scene specs ship fixed poses so captures and perf runs are comparable;
/// naming them keeps headless captures reader-proof, and an unknown name falls
/// back to the first pose with a warning rather than silently rendering the
/// wrong place.
fn world_pose(scene: SceneId) -> sdf_core::CameraPose {
    let poses = scenes::world(scene)
        .expect("world_pose is only called for world scenes")
        .poses;
    let Some(requested) = std::env::var("SDF_WORLD_POSE").ok() else {
        return poses[0];
    };
    if let Ok(index) = requested.parse::<usize>() {
        return poses[index.min(poses.len() - 1)];
    }
    match poses
        .iter()
        .find(|pose| pose.name.eq_ignore_ascii_case(requested.trim()))
    {
        Some(pose) => *pose,
        None => {
            eprintln!(
                "SDF_WORLD_POSE={requested} matched no pose; using {} (one of: {})",
                poses[0].name,
                poses
                    .iter()
                    .map(|pose| pose.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            poses[0]
        }
    }
}

fn backend_from_env(name: &str) -> Option<Backend> {
    match name {
        "teacher" | "gpu" => Some(Backend::Teacher),
        "brickmap" | "brick" => Some(Backend::Brickmap),
        "clipmap" | "clip" => Some(Backend::Clipmap),
        "dense" => Some(Backend::Dense),
        _ => None,
    }
}

/// Convert a padded BGRA/RGBA readback buffer to tightly packed RGB.
fn readback_to_rgb(
    width: u32,
    height: u32,
    bytes_per_row: u32,
    bgra: bool,
    data: &[u8],
) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    for row in 0..height {
        let row_start = (row * bytes_per_row) as usize;
        for x in 0..width {
            let i = row_start + (x * 4) as usize;
            if bgra {
                rgb.push(data[i + 2]);
                rgb.push(data[i + 1]);
                rgb.push(data[i]);
            } else {
                rgb.push(data[i]);
                rgb.push(data[i + 1]);
                rgb.push(data[i + 2]);
            }
        }
    }
    rgb
}

#[cfg(test)]
mod tests {
    use super::{SceneId, clipmap_coverage, readback_to_rgb, world_pages_enabled};

    #[test]
    fn worlds_default_to_their_region_levels() {
        // Environment overrides are intentionally tested by the profile tools;
        // skip this default check when one is present.
        if world_pages_enabled()
            || std::env::var_os("SDF_STREAM_REGION_LEVELS").is_some()
            || std::env::var_os("SDF_STREAM_L0_REGIONS").is_some()
            || std::env::var_os("SDF_STREAM_L1_REGIONS").is_some()
        {
            return;
        }
        assert_eq!(
            clipmap_coverage(SceneId::FbmWorld, true),
            sdf_core::Coverage::RingRegions(4)
        );
        assert_eq!(
            clipmap_coverage(SceneId::LargeWorld, true),
            sdf_core::Coverage::RingRegions(1)
        );
    }

    #[test]
    fn readback_unpads_and_swizzles() {
        let bgra = [
            10, 20, 30, 255, 40, 50, 60, 255, // row 0: B,G,R,A
            70, 80, 90, 255, 100, 110, 120, 255, // row 1
        ];
        assert_eq!(
            readback_to_rgb(2, 2, 8, true, &bgra),
            vec![30, 20, 10, 60, 50, 40, 90, 80, 70, 120, 110, 100]
        );

        let rgba = [1, 2, 3, 255, 4, 5, 6, 255];
        assert_eq!(
            readback_to_rgb(2, 1, 8, false, &rgba),
            vec![1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn readback_respects_row_padding() {
        // 1 pixel per row, 256-byte aligned stride.
        let mut data = vec![0u8; 256 * 2];
        data[0..4].copy_from_slice(&[9, 8, 7, 255]);
        data[256..260].copy_from_slice(&[6, 5, 4, 255]);
        assert_eq!(
            readback_to_rgb(1, 2, 256, true, &data),
            vec![7, 8, 9, 4, 5, 6]
        );
    }
}

#[cfg(test)]
mod edit_tool_tests {
    use super::{SPRAY_INTERVAL, viewport_brush_position};
    use std::time::Instant;

    #[test]
    fn viewport_brush_handles_a_trackpad_tap_and_a_held_press() {
        let ctx = egui::Context::default();
        let pos = egui::pos2(200.0, 150.0);
        let start = Instant::now();
        let mut next_spray = None;
        let button = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let mut frame = |events, now| {
            let input = egui::RawInput {
                // The native adapter starts here until it receives a focus event.
                focused: false,
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(400.0, 300.0),
                )),
                events,
                ..Default::default()
            };
            let mut placement = None;
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let rect = ui.available_rect_before_wrap();
                    let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
                    placement =
                        viewport_brush_position(&response, &mut next_spray, now, true, false);
                });
            });
            placement
        };

        assert_eq!(frame(vec![egui::Event::PointerMoved(pos)], start), None);
        assert_eq!(frame(vec![button(true), button(false)], start), Some(pos));
        assert_eq!(frame(vec![], start + SPRAY_INTERVAL), None);

        let press_time = start + SPRAY_INTERVAL * 2;
        assert_eq!(frame(vec![button(true)], press_time), Some(pos));
        assert_eq!(frame(vec![], press_time + SPRAY_INTERVAL / 2), None);
        assert_eq!(frame(vec![], press_time + SPRAY_INTERVAL), Some(pos));
        assert_eq!(
            frame(vec![button(false)], press_time + SPRAY_INTERVAL * 2),
            None
        );
        assert_eq!(frame(vec![], press_time + SPRAY_INTERVAL * 3), None);

        let press_time = press_time + SPRAY_INTERVAL * 4;
        assert_eq!(frame(vec![button(true)], press_time), Some(pos));
        assert_eq!(
            frame(
                vec![egui::Event::WindowFocused(false)],
                press_time + SPRAY_INTERVAL
            ),
            None
        );
        assert_eq!(frame(vec![], press_time + SPRAY_INTERVAL * 2), None);
    }

    use super::EditTool;

    #[test]
    fn edit_tool_toggles_off_and_restores_last_tool() {
        let mut tool = EditTool::Off;
        let mut last = EditTool::Difference;

        tool = tool.toggled(last);
        assert_eq!(tool, EditTool::Difference, "T turns the remembered tool on");
        last = tool;

        tool = tool.toggled(last);
        assert_eq!(tool, EditTool::Off, "T turns editing off");

        tool = tool.toggled(last);
        assert_eq!(
            tool,
            EditTool::Difference,
            "turning back on restores the paint tool"
        );
    }

    #[test]
    fn swap_switches_add_and_cut() {
        assert_eq!(EditTool::Union.swapped(), EditTool::Difference);
        assert_eq!(EditTool::Difference.swapped(), EditTool::Union);
        assert_eq!(EditTool::SmoothUnion.swapped(), EditTool::SmoothSubtract);
        assert_eq!(EditTool::SmoothSubtract.swapped(), EditTool::SmoothUnion);
        // X with editing off starts in cut mode rather than doing nothing.
        assert_eq!(EditTool::Off.swapped(), EditTool::Difference);
    }

    #[test]
    fn smooth_tools_pass_the_blend_radius_to_the_edit() {
        use sdf_core::EditOp;

        assert_eq!(
            EditTool::SmoothUnion.op(0.25),
            Some(EditOp::SmoothUnion { k: 0.25 })
        );
        assert_eq!(
            EditTool::SmoothSubtract.op(0.5),
            Some(EditOp::SmoothSubtract { k: 0.5 })
        );
        assert_eq!(EditTool::SmoothUnion.op(0.0), Some(EditOp::Union));
        assert_eq!(EditTool::SmoothSubtract.op(0.0), Some(EditOp::Subtract));
    }
}

#[cfg(test)]
mod edit_tests {
    use sdf_core::revision::EditSession;
    use sdf_core::{EditOp, Node, Vec3};

    fn session_with(base: &Node, edits: &[(bool, Vec3, f64)]) -> EditSession {
        let mut session = EditSession::new(base.clone()).expect("session");
        for &(subtract, centre, radius) in edits {
            let op = if subtract {
                EditOp::Subtract
            } else {
                EditOp::Union
            };
            session.add(op, Node::translate(centre, Node::sphere(radius)));
        }
        session
    }

    #[test]
    fn edits_compose_in_order() {
        let base = Node::sphere(1.0);
        // Add a lobe outside the base sphere, and cut a chunk out of its left side.
        let session = session_with(
            &base,
            &[
                (false, Vec3::new(1.6, 0.0, 0.0), 0.6),
                (true, Vec3::new(-0.9, 0.0, 0.0), 0.6),
            ],
        );
        let scene = session.scene();
        // The lobe is solid just outside the base.
        assert!(scene.eval(Vec3::new(1.9, 0.0, 0.0)) < 0.0);
        // The cut removed material that was inside the base.
        assert!(scene.eval(Vec3::new(-0.9, 0.0, 0.0)) > 0.0);
        // Untouched surface is still there.
        assert!(scene.eval(Vec3::new(0.0, 1.0, 0.0)).abs() < 1e-9);
    }

    #[test]
    fn edit_order_is_respected() {
        // Cutting and then filling the same spot leaves it solid; filling and
        // then cutting leaves it empty. Both are the same two edits.
        let base = Node::sphere(1.0);
        let filler = (false, Vec3::new(-0.9, 0.0, 0.0), 0.4);
        let cut = (true, Vec3::new(-0.9, 0.0, 0.0), 0.6);
        let probe = Vec3::new(-0.9, 0.0, 0.0);

        let filled_last = session_with(&base, &[cut, filler]);
        assert!(
            filled_last.scene().eval(probe) < 0.0,
            "the filler should win"
        );

        let cut_last = session_with(&base, &[filler, cut]);
        assert!(cut_last.scene().eval(probe) > 0.0, "the cut should win");
    }

    #[test]
    fn no_edits_preserve_the_scene() {
        let base = Node::sphere(1.0);
        let scene = session_with(&base, &[]).scene();
        for p in [
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.5, 0.0),
        ] {
            assert_eq!(scene.eval(p), base.eval(p));
        }
    }

    #[test]
    fn undo_and_clear_return_to_the_loaded_scene() {
        let base = Node::sphere(1.0);
        let mut session = session_with(&base, &[(false, Vec3::new(2.0, 0.0, 0.0), 0.5)]);
        let edited = session.freeze();
        assert_eq!(edited.list.len(), 2);
        assert!(session.undo());
        let undone = session.freeze();
        assert_eq!(undone.list.len(), 1);
        assert_eq!(
            undone.scene.eval(Vec3::new(2.0, 0.0, 0.0)),
            base.eval(Vec3::new(2.0, 0.0, 0.0))
        );
    }
}
