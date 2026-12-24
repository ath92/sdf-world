//! Pointer, wheel, and keyboard input for the canvas viewer.
//!
//! Handlers record intent in [`Input`] for the frame loop. Hover also moves
//! the DOM ring directly, without borrowing the renderer or tracing a ray.

use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::rc::Rc;

use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use web_sys::{
    AddEventListenerOptions, Element, HtmlCanvasElement, HtmlElement, KeyboardEvent, MouseEvent,
    PointerEvent, WheelEvent,
};

const SHIFT_TAP_MS: f64 = 300.0;
const TAP_MS: f64 = 200.0;
const TAP_SLOP: f64 = 8.0;
const COMPACT_MAX_WIDTH: u32 = 720;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DragMode {
    Orbit,
    Pan,
}

/// Map `Digit1`..`Digit9` (and the numpad equivalents) to a brush preset.
fn brush_preset(code: &str) -> Option<u8> {
    let digit = code
        .strip_prefix("Digit")
        .or_else(|| code.strip_prefix("Numpad"))?
        .parse::<u8>()
        .ok()?;
    (1..=9).contains(&digit).then_some(digit)
}

fn is_arrow_key(code: &str) -> bool {
    matches!(code, "ArrowUp" | "ArrowDown" | "ArrowLeft" | "ArrowRight")
}

enum PointerGesture {
    Drag(DragMode),
    Paint,
    /// A sculpt brush stroke that falls back to orbiting when it starts on
    /// empty space. The shell decides from the first stamp's pick.
    Sculpt,
    TapOrSwivel {
        touch: bool,
        tap: Option<PendingTap>,
    },
    Pinch {
        second: TouchContact,
    },
    /// Three-finger drag pans the sculpt camera; lifting any navigation
    /// finger ends the gesture instead of reverting to the brush.
    Pan3 {
        second: TouchContact,
        third: TouchContact,
    },
}

struct PendingTap {
    origin: (f64, f64),
    deadline: f64,
}

struct TouchContact {
    id: i32,
    position: (f64, f64),
}

fn separation(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

#[derive(Clone, Copy)]
pub struct BrushPress {
    pub position: (f64, f64),
    pub timestamp: f64,
    pub invert: bool,
}

/// Ordered sculpt input, including a distinct release position. The viewer can
/// defer the tail of a gesture when the revision queue has backpressure.
#[derive(Clone, Copy)]
pub enum SculptEvent {
    Press(BrushPress),
    Move((f64, f64), f64),
    Release((f64, f64), Option<f64>),
}

#[derive(Default)]
pub struct Input {
    keys: HashSet<String>,
    shift_pressed_at: Option<f64>,
    gesture: Option<PointerGesture>,
    pointer_id: Option<i32>,
    last_position: (f64, f64),
    cursor: Option<(f64, f64)>,
    hovering: bool,
    drag: Option<(DragMode, f64, f64)>,
    /// Press position of an orbit drag that started since the last frame. The
    /// shell traces this ray once to pick the drag's orbit pivot.
    orbit_begin: Option<(f64, f64)>,
    /// An orbit drag ended since the last frame, dropping its picked pivot.
    orbit_end: bool,
    scroll: f64,
    pinch_pixels: f64,
    viewport_height: f64,
    compact_controls: bool,
    pub tap_to_shoot: bool,
    brush_enabled: bool,
    sculpt_mode: bool,
    brush_presses: VecDeque<BrushPress>,
    sculpt_events: Vec<SculptEvent>,
    pub wake_brush: Option<Box<dyn Fn()>>,
    started: bool,
    pointer_locked: bool,
    pointer_lock_error: bool,
    walking: bool,
    jump: bool,
    look_dx: f64,
    look_dy: f64,
    two_finger_dx: f64,
    two_finger_dy: f64,
    three_finger_dx: f64,
    three_finger_dy: f64,
    pub edit_mode_request: Option<u8>,
    pub brush_add_request: Option<bool>,
    pub brush_request: Option<f64>,
    pub brush_preset: Option<u8>,
    pub smoothness_request: Option<f64>,
    pub deformation_strength_request: Option<f64>,
    pub brush_strength_request: Option<f64>,
    pub symmetry_actions: Vec<crate::symmetry::Action>,
    pub material_request: Option<usize>,
    pub material_color_request: Option<[u8; 3]>,
    pub material_metalness_request: Option<f64>,
    pub material_roughness_request: Option<f64>,
    pub edit_toggle: bool,
    pub edit_swap: bool,
    pub shoot: bool,
    tap_shots: Vec<(f64, f64)>,
    pub cut_pipe_toggle: bool,
    pub smooth_brush_toggle: bool,
    pub undo: bool,
    pub redo: bool,
    pub brush_minus: bool,
    pub brush_plus: bool,
    pub scene_request: Option<usize>,
    pub landing_request: Option<usize>,
    next_landing: bool,
    pub quality_request: Option<usize>,
    pub lod_request: Option<crate::lod::Settings>,
    pub lod_level_toggle: bool,
    pub shadows_request: Option<bool>,
    pub reset_camera: bool,
    pub frame_scene: bool,
    pub cycle_debug: bool,
    pub toggle_ui: bool,
}

impl Input {
    pub fn new(walking: bool) -> Self {
        Self {
            walking,
            ..Self::default()
        }
    }

    pub fn set_brush_enabled(&mut self, enabled: bool) {
        self.brush_enabled = enabled;
        if !enabled {
            self.brush_presses.clear();
            self.sculpt_events.clear();
            if matches!(
                self.gesture,
                Some(PointerGesture::Paint | PointerGesture::Sculpt)
            ) {
                self.end_pointer();
            }
        }
    }

    /// The sculpt workspace opens without a Start click and never captures
    /// the pointer: the cursor is the tool, not a first-person crosshair.
    pub fn set_sculpt_mode(&mut self, sculpt: bool) {
        if self.sculpt_mode != sculpt {
            self.cancel_pointer();
        }
        self.sculpt_mode = sculpt;
        if sculpt {
            self.walking = false;
            self.jump = false;
            self.set_brush_enabled(true);
        }
    }

    pub fn mark_started(&mut self) {
        self.started = true;
    }

    pub fn cursor(&self) -> Option<(f64, f64)> {
        self.cursor.filter(|_| !self.pointer_locked)
    }

    /// Holding Alt temporarily inverts the sculpt brush.
    pub fn alt_held(&self) -> bool {
        self.keys.contains("AltLeft") || self.keys.contains("AltRight")
    }

    /// A release keeps the ring visible but is not a new hover sample.
    pub fn hovering(&self) -> bool {
        self.hovering && self.gesture.is_none() && self.cursor().is_some()
    }

    fn begin_pointer(&mut self, pointer: &PointerEvent) -> bool {
        self.hovering = false;
        self.shift_pressed_at = None;
        if !self.started {
            return false;
        }
        let id = pointer.pointer_id();
        let position = (f64::from(pointer.client_x()), f64::from(pointer.client_y()));
        let touch = pointer.pointer_type() == "touch";
        if self.pointer_id.is_some() {
            if self.compact_controls && touch && pointer.button() == 0 {
                if matches!(
                    self.gesture,
                    Some(PointerGesture::TapOrSwivel { touch: true, .. } | PointerGesture::Sculpt)
                ) {
                    // In the sculpt workspace the second finger leaves the brush
                    // and becomes an orbit/pinch gesture.
                    if matches!(self.gesture, Some(PointerGesture::Sculpt)) {
                        // If the first finger has not been consumed by a frame,
                        // two-finger navigation never creates a stray dab.
                        let press = self.sculpt_events.iter().rposition(|event| {
                            matches!(event, SculptEvent::Press(_) | SculptEvent::Release(..))
                        });
                        if let Some(index) = press.filter(|&index| {
                            matches!(self.sculpt_events[index], SculptEvent::Press(_))
                        }) {
                            self.sculpt_events.truncate(index);
                            self.drag = None;
                        } else {
                            self.queue_brush(SculptEvent::Release(
                                self.last_position,
                                Some(pointer.time_stamp()),
                            ));
                        }
                    }
                    self.gesture = Some(PointerGesture::Pinch {
                        second: TouchContact { id, position },
                    });
                    return true;
                }
                if self.sculpt_mode {
                    if let Some(PointerGesture::Pinch { second }) = &self.gesture {
                        // A third finger turns orbit/pinch into a pan gesture.
                        let second = TouchContact {
                            id: second.id,
                            position: second.position,
                        };
                        self.gesture = Some(PointerGesture::Pan3 {
                            second,
                            third: TouchContact { id, position },
                        });
                        self.pinch_pixels = 0.0;
                        self.two_finger_dx = 0.0;
                        self.two_finger_dy = 0.0;
                        return true;
                    }
                }
            }
            return false;
        }
        let shift = pointer.shift_key();
        let gesture = match pointer.button() {
            0 if self.sculpt_mode && !shift && self.brush_enabled => {
                self.queue_brush(SculptEvent::Press(BrushPress {
                    position,
                    timestamp: pointer.time_stamp(),
                    invert: pointer.alt_key(),
                }));
                PointerGesture::Sculpt
            }
            // A plain drag paints in the sculpt workspace, so Shift+drag is
            // the explicit orbit gesture; off-clay presses still fall back.
            0 if self.sculpt_mode && shift => PointerGesture::Drag(DragMode::Orbit),
            0 if self.compact_controls => PointerGesture::TapOrSwivel {
                touch,
                tap: Some(PendingTap {
                    origin: position,
                    deadline: pointer.time_stamp() + TAP_MS,
                }),
            },
            2 => PointerGesture::Drag(DragMode::Pan),
            _ if self.compact_controls => return false,
            0 if !shift && self.brush_enabled => {
                self.brush_presses.push_back(BrushPress {
                    position,
                    timestamp: pointer.time_stamp(),
                    invert: false,
                });
                PointerGesture::Paint
            }
            0 if !shift => PointerGesture::Drag(DragMode::Orbit),
            0 | 1 => PointerGesture::Drag(DragMode::Pan),
            _ => return false,
        };
        if matches!(gesture, PointerGesture::Drag(DragMode::Orbit)) {
            self.orbit_begin = Some(position);
        }
        self.gesture = Some(gesture);
        self.pointer_id = Some(id);
        self.last_position = position;
        self.cursor = Some(position);
        true
    }

    fn add_drag(&mut self, mode: DragMode, from: (f64, f64), to: (f64, f64)) {
        let dx = to.0 - from.0;
        let dy = to.1 - from.1;
        if dx == 0.0 && dy == 0.0 {
            return;
        }
        match self.drag.as_mut() {
            Some((current, total_x, total_y)) if *current == mode => {
                *total_x += dx;
                *total_y += dy;
            }
            _ => self.drag = Some((mode, dx, dy)),
        }
    }

    fn swivel_pointer(&mut self, position: (f64, f64)) {
        let Some(PointerGesture::TapOrSwivel { tap, .. }) = &mut self.gesture else {
            return;
        };
        let mut from = self.last_position;
        self.last_position = position;
        if let Some(press) = tap {
            if separation(press.origin, position) < TAP_SLOP {
                return;
            }
            from = press.origin;
            *tap = None;
        }
        self.look_dx += position.0 - from.0;
        self.look_dy += position.1 - from.1;
    }

    fn move_pointer(&mut self, id: i32, buttons: u16, x: f64, y: f64, timestamp: f64) {
        let position = (x, y);
        if !self.pointer_locked {
            self.hovering = buttons == 0 && self.gesture.is_none();
            // Track hover as well as drags so shots can aim at the cursor.
            self.cursor = Some(position);
        }
        if let Some(PointerGesture::Pan3 { second, third }) = self.gesture.as_mut() {
            let first = self.last_position;
            let second_pos = second.position;
            let third_pos = third.position;
            let before_mid = (
                (first.0 + second_pos.0 + third_pos.0) / 3.0,
                (first.1 + second_pos.1 + third_pos.1) / 3.0,
            );
            let (first, second_pos, third_pos) = if self.pointer_id == Some(id) {
                (position, second_pos, third_pos)
            } else if second.id == id {
                (first, position, third_pos)
            } else if third.id == id {
                (first, second_pos, position)
            } else {
                return;
            };
            let after_mid = (
                (first.0 + second_pos.0 + third_pos.0) / 3.0,
                (first.1 + second_pos.1 + third_pos.1) / 3.0,
            );
            self.three_finger_dx += after_mid.0 - before_mid.0;
            self.three_finger_dy += after_mid.1 - before_mid.1;
            if self.pointer_id == Some(id) {
                self.last_position = position;
            } else if second.id == id {
                second.position = position;
            } else {
                third.position = position;
            }
            return;
        }
        if let Some(PointerGesture::Pinch { second }) = self.gesture.as_mut() {
            let (moved, stationary) = if self.pointer_id == Some(id) {
                (&mut self.last_position, second.position)
            } else if id == second.id {
                (&mut second.position, self.last_position)
            } else {
                return;
            };
            let before_mid = (
                (moved.0 + stationary.0) * 0.5,
                (moved.1 + stationary.1) * 0.5,
            );
            let before = separation(*moved, stationary);
            let after = separation(position, stationary);
            let after_mid = (
                (position.0 + stationary.0) * 0.5,
                (position.1 + stationary.1) * 0.5,
            );
            self.pinch_pixels += after - before;
            self.two_finger_dx += after_mid.0 - before_mid.0;
            self.two_finger_dy += after_mid.1 - before_mid.1;
            *moved = position;
            return;
        }
        if self.pointer_id != Some(id) {
            return;
        }
        if matches!(self.gesture, Some(PointerGesture::Sculpt)) {
            if buttons & 1 == 0 {
                self.queue_brush(SculptEvent::Release(position, Some(timestamp)));
            } else {
                self.queue_brush(SculptEvent::Move(position, timestamp));
            }
        }
        // A chorded mouse release can arrive as pointermove.
        match self.gesture {
            Some(
                PointerGesture::Paint | PointerGesture::Sculpt | PointerGesture::TapOrSwivel { .. },
            ) if buttons & 1 == 0 => {
                self.end_pointer();
            }
            Some(PointerGesture::Sculpt) => {
                self.add_drag(DragMode::Orbit, self.last_position, position);
            }
            Some(PointerGesture::TapOrSwivel { .. }) => {
                self.swivel_pointer(position);
                return;
            }
            Some(PointerGesture::Drag(mode)) if !self.pointer_locked => {
                self.add_drag(mode, self.last_position, position);
            }
            _ => {}
        }
        if !self.pointer_locked {
            self.last_position = position;
        }
    }

    pub fn set_pointer_locked(&mut self, locked: bool) {
        if self.pointer_locked != locked {
            self.cancel_pointer();
        }
        self.started |= locked;
        self.pointer_locked = locked;
        self.cursor = None;
        self.look_dx = 0.0;
        self.look_dy = 0.0;
    }

    pub fn add_look(&mut self, dx: f64, dy: f64) {
        if self.pointer_locked {
            self.look_dx += dx;
            self.look_dy += dy;
        }
    }

    fn end_pointer(&mut self) {
        self.hovering = false;
        if matches!(self.gesture, Some(PointerGesture::Drag(DragMode::Orbit))) {
            self.orbit_end = true;
        }
        self.gesture = None;
        self.pointer_id = None;
    }

    fn release_pointer(&mut self, pointer: &PointerEvent) {
        if matches!(self.gesture, Some(PointerGesture::Sculpt)) {
            let position = (f64::from(pointer.client_x()), f64::from(pointer.client_y()));
            self.queue_brush(SculptEvent::Release(position, Some(pointer.time_stamp())));
            self.last_position = position;
            self.cursor = Some(position);
        } else if matches!(self.gesture, Some(PointerGesture::TapOrSwivel { .. }))
            && pointer.button() == 0
        {
            let position = (f64::from(pointer.client_x()), f64::from(pointer.client_y()));
            self.swivel_pointer(position);
            let timestamp = pointer.time_stamp();
            if matches!(&self.gesture, Some(PointerGesture::TapOrSwivel { tap: Some(tap), .. })
                if timestamp < tap.deadline)
            {
                if self.tap_to_shoot {
                    self.tap_shots.push(position);
                } else if self.brush_enabled {
                    self.brush_presses.push_back(BrushPress {
                        position,
                        timestamp,
                        invert: false,
                    });
                }
            }
        }
        self.end_pointer();
    }

    fn finish_pointer(&mut self, pointer: &PointerEvent, cancelled: bool) {
        let primary = self.pointer_id == Some(pointer.pointer_id());
        if let Some(PointerGesture::Pan3 { second, third }) = &self.gesture {
            if primary || second.id == pointer.pointer_id() || third.id == pointer.pointer_id() {
                // Lifting any navigation finger ends the pan instead of
                // turning a remaining finger back into a brush.
                self.end_pointer();
                return;
            }
        } else if let Some(PointerGesture::Pinch { second }) = &self.gesture {
            if primary || second.id == pointer.pointer_id() {
                if self.sculpt_mode {
                    // Lifting either navigation finger ends the gesture instead
                    // of turning the remaining finger back into a brush.
                    self.end_pointer();
                    if cancelled {
                        self.pinch_pixels = 0.0;
                    }
                    return;
                }
                if primary {
                    self.pointer_id = Some(second.id);
                    self.last_position = second.position;
                }
                // The remaining finger can swivel, but releasing it cannot tap.
                self.gesture = Some(PointerGesture::TapOrSwivel {
                    touch: true,
                    tap: None,
                });
                if cancelled {
                    self.pinch_pixels = 0.0;
                }
            }
        } else if primary {
            if cancelled {
                self.cancel_pointer();
            } else {
                self.release_pointer(pointer);
            }
        }
    }

    pub fn cancel_pointer(&mut self) {
        if matches!(self.gesture, Some(PointerGesture::Sculpt)) {
            self.queue_brush(SculptEvent::Release(self.last_position, None));
        }
        self.end_pointer();
        self.drag = None;
        self.pinch_pixels = 0.0;
        self.two_finger_dx = 0.0;
        self.two_finger_dy = 0.0;
        self.three_finger_dx = 0.0;
        self.three_finger_dy = 0.0;
        self.brush_presses.clear();
        self.shift_pressed_at = None;
        self.look_dx = 0.0;
        self.look_dy = 0.0;
    }

    fn queue_brush(&mut self, event: SculptEvent) {
        if self.sculpt_events.is_empty() {
            if let Some(wake) = &self.wake_brush {
                wake();
            }
        }
        self.sculpt_events.push(event);
    }

    pub fn finish_brush_input(&mut self) -> Vec<SculptEvent> {
        self.cancel_pointer();
        std::mem::take(&mut self.sculpt_events)
    }

    pub fn pending_sculpt_input(&self) -> bool {
        !self.sculpt_events.is_empty()
            || self.undo
            || self.redo
            || !self.symmetry_actions.is_empty()
    }

    pub fn clear_sculpt_events(&mut self) {
        self.sculpt_events.clear();
    }

    pub fn leave_canvas(&mut self) {
        if !self.pointer_locked && self.gesture.is_none() {
            self.cursor = None;
        }
    }

    pub fn add_scroll(&mut self, delta: f64) {
        self.scroll += delta;
        self.shift_pressed_at = None;
    }

    pub fn take_scroll(&mut self) -> f64 {
        std::mem::take(&mut self.scroll)
    }

    pub fn enter_flight(&mut self) {
        self.walking = false;
        self.jump = false;
    }

    pub fn walking(&self) -> bool {
        self.walking && !self.compact_controls
    }

    pub fn compact_controls(&self) -> bool {
        self.compact_controls
    }

    pub fn key_down(&self, code: &str) -> bool {
        self.keys.contains(code)
    }

    fn axis(&self, negative: &[&str], positive: &[&str]) -> f64 {
        let held = |codes: &[&str]| codes.iter().any(|code| self.key_down(code));
        f64::from(held(positive)) - f64::from(held(negative))
    }

    fn is_walk_key(&self, code: &str) -> bool {
        self.walking()
            && (is_arrow_key(code) || matches!(code, "KeyW" | "KeyA" | "KeyS" | "KeyD" | "Space"))
    }

    /// Take this frame's one-shot actions and held-key state.
    pub fn take_frame(&mut self) -> FrameInput {
        FrameInput {
            scene_request: self.scene_request.take(),
            landing_request: self.landing_request.take(),
            next_landing: std::mem::take(&mut self.next_landing),
            quality_request: self.quality_request.take(),
            lod_request: self.lod_request.take(),
            lod_level_toggle: std::mem::take(&mut self.lod_level_toggle),
            shadows_request: self.shadows_request.take(),
            reset_camera: std::mem::take(&mut self.reset_camera),
            frame_scene: std::mem::take(&mut self.frame_scene),
            cycle_debug: std::mem::take(&mut self.cycle_debug),
            toggle_ui: std::mem::take(&mut self.toggle_ui),
            started: self.started,
            walking: self.walking(),
            jump: std::mem::take(&mut self.jump),
            drag: self.drag.take(),
            orbit_begin: self.orbit_begin.take(),
            orbit_end: std::mem::take(&mut self.orbit_end),
            scroll: self.take_scroll(),
            pinch_pixels: std::mem::take(&mut self.pinch_pixels),
            two_finger_orbit: if self.two_finger_dx != 0.0 || self.two_finger_dy != 0.0 {
                let orbit = (self.two_finger_dx, self.two_finger_dy);
                self.two_finger_dx = 0.0;
                self.two_finger_dy = 0.0;
                Some(orbit)
            } else {
                None
            },
            three_finger_pan: if self.three_finger_dx != 0.0 || self.three_finger_dy != 0.0 {
                let pan = (self.three_finger_dx, self.three_finger_dy);
                self.three_finger_dx = 0.0;
                self.three_finger_dy = 0.0;
                Some(pan)
            } else {
                None
            },
            forward: self.axis(&["KeyS", "ArrowDown"], &["KeyW", "ArrowUp"]),
            right: self.axis(&["KeyA", "ArrowLeft"], &["KeyD", "ArrowRight"]),
            up: self.axis(&["KeyQ"], &["KeyE"]),
            fast: self.keys.contains("ShiftLeft") || self.keys.contains("ShiftRight"),
            slow: self.keys.contains("ControlLeft") || self.keys.contains("ControlRight"),
            viewport_height: self.viewport_height,
            brush_press: self.brush_presses.pop_front(),
            sculpt_events: std::mem::take(&mut self.sculpt_events),
            brush_held: matches!(
                self.gesture,
                Some(PointerGesture::Paint | PointerGesture::Sculpt)
            )
            .then_some(self.last_position),
            invert: self.sculpt_mode && self.alt_held(),
            look: if self.look_dx != 0.0 || self.look_dy != 0.0 {
                let look = (self.look_dx, self.look_dy);
                self.look_dx = 0.0;
                self.look_dy = 0.0;
                Some(look)
            } else {
                None
            },
            pointer_locked: self.pointer_locked,
            pointer_lock_error: std::mem::take(&mut self.pointer_lock_error),
            edit_mode_request: self.edit_mode_request.take(),
            brush_add_request: self.brush_add_request.take(),
            brush_request: self.brush_request.take(),
            brush_preset: self.brush_preset.take(),
            smoothness_request: self.smoothness_request.take(),
            deformation_strength_request: self.deformation_strength_request.take(),
            brush_strength_request: self.brush_strength_request.take(),
            symmetry_actions: std::mem::take(&mut self.symmetry_actions),
            material_request: self.material_request.take(),
            material_color_request: self.material_color_request.take(),
            material_metalness_request: self.material_metalness_request.take(),
            material_roughness_request: self.material_roughness_request.take(),
            edit_toggle: std::mem::take(&mut self.edit_toggle),
            edit_swap: std::mem::take(&mut self.edit_swap),
            shoot: std::mem::take(&mut self.shoot),
            tap_shots: std::mem::take(&mut self.tap_shots),
            cursor: self.cursor,
            cut_pipe_toggle: std::mem::take(&mut self.cut_pipe_toggle),
            smooth_brush_toggle: std::mem::take(&mut self.smooth_brush_toggle),
            undo: std::mem::take(&mut self.undo),
            redo: std::mem::take(&mut self.redo),
            brush_minus: std::mem::take(&mut self.brush_minus),
            brush_plus: std::mem::take(&mut self.brush_plus),
        }
    }
}

/// The input state a single frame consumes.
pub struct FrameInput {
    pub scene_request: Option<usize>,
    pub landing_request: Option<usize>,
    pub next_landing: bool,
    pub quality_request: Option<usize>,
    pub lod_request: Option<crate::lod::Settings>,
    pub lod_level_toggle: bool,
    pub shadows_request: Option<bool>,
    pub reset_camera: bool,
    pub frame_scene: bool,
    pub cycle_debug: bool,
    pub toggle_ui: bool,
    pub started: bool,
    pub walking: bool,
    pub jump: bool,
    pub drag: Option<(DragMode, f64, f64)>,
    /// Press position of an orbit drag that started since the last frame.
    pub orbit_begin: Option<(f64, f64)>,
    /// An orbit drag ended since the last frame.
    pub orbit_end: bool,
    pub scroll: f64,
    pub pinch_pixels: f64,
    /// Two-finger midpoint travel, used as an orbit drag in the sculpt workspace.
    pub two_finger_orbit: Option<(f64, f64)>,
    /// Three-finger midpoint travel, used as a pan drag in the sculpt workspace.
    pub three_finger_pan: Option<(f64, f64)>,
    pub forward: f64,
    pub right: f64,
    pub up: f64,
    pub fast: bool,
    pub slow: bool,
    pub viewport_height: f64,
    pub brush_press: Option<BrushPress>,
    pub sculpt_events: Vec<SculptEvent>,
    pub brush_held: Option<(f64, f64)>,
    /// Modifier state for ordinary brush stamps. Sculpt captures Alt at press.
    pub invert: bool,
    pub look: Option<(f64, f64)>,
    pub pointer_locked: bool,
    pub pointer_lock_error: bool,
    pub edit_mode_request: Option<u8>,
    pub brush_add_request: Option<bool>,
    pub brush_request: Option<f64>,
    pub brush_preset: Option<u8>,
    pub smoothness_request: Option<f64>,
    pub deformation_strength_request: Option<f64>,
    pub brush_strength_request: Option<f64>,
    pub symmetry_actions: Vec<crate::symmetry::Action>,
    pub material_request: Option<usize>,
    pub material_color_request: Option<[u8; 3]>,
    pub material_metalness_request: Option<f64>,
    pub material_roughness_request: Option<f64>,
    pub edit_toggle: bool,
    pub edit_swap: bool,
    pub shoot: bool,
    pub tap_shots: Vec<(f64, f64)>,
    pub cursor: Option<(f64, f64)>,
    pub cut_pipe_toggle: bool,
    pub smooth_brush_toggle: bool,
    pub undo: bool,
    pub redo: bool,
    pub brush_minus: bool,
    pub brush_plus: bool,
}

/// Keeps the event closures alive for the page's lifetime.
pub struct InputHandlers {
    _closures: Vec<Closure<dyn FnMut(web_sys::Event)>>,
}

pub fn position_brush_cursor(cursor: &HtmlElement, (x, y): (f64, f64)) {
    let _ = cursor.style().set_property(
        "transform",
        &format!("translate({x:.1}px, {y:.1}px) translate(-50%, -50%)"),
    );
}

pub fn install(
    canvas: &HtmlCanvasElement,
    start_button: &HtmlElement,
    input: Rc<RefCell<Input>>,
    brush_cursor: HtmlElement,
) -> InputHandlers {
    let mut closures: Vec<Closure<dyn FnMut(web_sys::Event)>> = Vec::new();

    {
        let canvas = canvas.clone();
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
            let mut state = input.borrow_mut();
            if state.compact_controls || state.sculpt_mode {
                state.started = true;
                return;
            }
            drop(state);
            // Pointer lock needs the browser's click activation, so request it
            // here instead of deferring it to the frame loop.
            canvas.request_pointer_lock();
        }) as Box<dyn FnMut(web_sys::Event)>);
        start_button
            .add_event_listener_with_callback("click", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // A press starts a camera gesture, a brush stroke, or a pending tap.
    {
        let input = Rc::clone(&input);
        let canvas_for_capture = canvas.clone();
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                return;
            };
            let mut state = input.borrow_mut();
            if state.begin_pointer(&pointer) {
                if !state.pointer_locked {
                    let _ = canvas_for_capture.set_pointer_capture(pointer.pointer_id());
                }
                pointer.prevent_default();
            }
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback("pointerdown", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // Pointer move: update the brush position or the camera drag.
    {
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                return;
            };
            let mut state = input.borrow_mut();
            // The browser can pack several physical samples into one pointermove.
            // In the sculpt workspace those samples are the centerline of a drag,
            // so preserve them instead of seeing only the frame's final point.
            if state.sculpt_mode
                && matches!(state.gesture, Some(PointerGesture::Sculpt))
                && js_sys::Reflect::has(pointer.as_ref(), &JsValue::from_str("getCoalescedEvents"))
                    .unwrap_or(false)
            {
                for value in PointerEvent::get_coalesced_events(&pointer).iter() {
                    let Ok(sample) = value.dyn_into::<PointerEvent>() else {
                        continue;
                    };
                    state.move_pointer(
                        sample.pointer_id(),
                        sample.buttons(),
                        f64::from(sample.client_x()),
                        f64::from(sample.client_y()),
                        sample.time_stamp(),
                    );
                }
            }
            state.move_pointer(
                pointer.pointer_id(),
                pointer.buttons(),
                pointer.client_x() as f64,
                pointer.client_y() as f64,
                pointer.time_stamp(),
            );
            // Let the compositor follow hover immediately, independent of
            // the render timer. Surface picks and drag constraints stay in
            // the frame loop, at most once per frame for the latest sample.
            if state.sculpt_mode && state.gesture.is_none() && pointer.buttons() == 0 {
                if let Some(position) = state.cursor() {
                    position_brush_cursor(&brush_cursor, position);
                }
            }
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback("pointermove", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // The sculpt cursor is a DOM ring at the last canvas position; hide it
    // when the pointer moves over the tool panels or leaves the window.
    {
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
            input.borrow_mut().leave_canvas();
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback("pointerleave", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // A release preserves the initial stamp even if it happened between frames.
    for name in ["pointerup", "pointercancel", "lostpointercapture"] {
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let Ok(pointer) = event.dyn_into::<PointerEvent>() else {
                return;
            };
            input
                .borrow_mut()
                .finish_pointer(&pointer, name != "pointerup");
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback(name, closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // Reserve right-drag for camera controls.
    {
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            event.prevent_default();
        }) as Box<dyn FnMut(web_sys::Event)>);
        canvas
            .add_event_listener_with_callback("contextmenu", closure.as_ref().unchecked_ref())
            .ok();
        closures.push(closure);
    }

    // Wheel zoom. Non-passive so the page does not scroll behind the viewer.
    {
        let input = Rc::clone(&input);
        let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
            let Ok(wheel) = event.dyn_into::<WheelEvent>() else {
                return;
            };
            wheel.prevent_default();
            let scale = match wheel.delta_mode() {
                1 => 16.0,
                2 => 400.0,
                _ => 1.0,
            };
            // Desktop trackpad pinch arrives as ctrl+wheel (Chrome, Firefox)
            // with the opposite sign of the touch pinch: pinch-open sends
            // deltaY < 0, the same sign browsers use for page zoom-in. Flip
            // it so spreading fingers zooms in, matching the touch path;
            // plain wheel keeps its direction.
            let delta = wheel.delta_y() * scale;
            input
                .borrow_mut()
                .add_scroll(if wheel.ctrl_key() { -delta } else { delta });
        }) as Box<dyn FnMut(web_sys::Event)>);
        let options = AddEventListenerOptions::new();
        options.set_passive(false);
        canvas
            .add_event_listener_with_callback_and_add_event_listener_options(
                "wheel",
                closure.as_ref().unchecked_ref(),
                &options,
            )
            .ok();
        closures.push(closure);
    }

    // Keyboard on the window so keys work before the canvas is focused.
    if let Some(window) = web_sys::window() {
        {
            let input = Rc::clone(&input);
            let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
                let mut state = input.borrow_mut();
                state.cancel_pointer();
                state.keys.clear();
            }) as Box<dyn FnMut(web_sys::Event)>);
            window
                .add_event_listener_with_callback("blur", closure.as_ref().unchecked_ref())
                .ok();
            closures.push(closure);
        }
        let lock_canvas = canvas.clone();
        {
            let input = Rc::clone(&input);
            let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
                let Ok(key) = event.dyn_into::<KeyboardEvent>() else {
                    return;
                };
                let code = key.code();
                let mut state = input.borrow_mut();
                if !state.started {
                    return;
                }
                if key.type_() == "keydown" {
                    let sculpt = state.sculpt_mode;
                    if key
                        .target()
                        .and_then(|target| target.dyn_into::<Element>().ok())
                        .is_some_and(|element| {
                            let id = element.id();
                            id.contains("-symmetry-offset-")
                                || matches!(
                                    id.as_str(),
                                    "sculpt-lod-bias-distance" | "sculpt-lod-extra-distance"
                                )
                        })
                    {
                        return;
                    }
                    if code == "Space"
                        && key
                            .target()
                            .and_then(|target| target.dyn_into::<Element>().ok())
                            .is_some_and(|element| element.id() == "landing")
                    {
                        return;
                    }
                    if is_arrow_key(&code) {
                        let control_focused = key
                            .target()
                            .and_then(|target| target.dyn_into::<Element>().ok())
                            .is_some_and(|element| {
                                matches!(
                                    element.local_name().as_str(),
                                    "input" | "select" | "textarea"
                                )
                            });
                        if control_focused || key.alt_key() || key.meta_key() {
                            return;
                        }
                        key.prevent_default();
                    }
                    if !key.repeat() && !state.is_walk_key(&code) {
                        // Walking does not use Shift for speed, so walking and
                        // jumping keys can be held on either side of the tap.
                        state.shift_pressed_at = (!sculpt
                            && matches!(code.as_str(), "ShiftLeft" | "ShiftRight")
                            && state.keys.iter().all(|held| state.is_walk_key(held))
                            && state.gesture.is_none()
                            && !key.ctrl_key()
                            && !key.meta_key()
                            && !key.alt_key())
                        .then(|| key.time_stamp());
                    }
                    state.keys.insert(code.clone());
                    if code == "Space" && state.walking() {
                        key.prevent_default();
                    }
                    // One-shot actions ignore auto-repeat; holding F must not
                    // bounce pointer lock on and off.
                    if !key.repeat() {
                        match code.as_str() {
                            "KeyR" => state.reset_camera = true,
                            "KeyG" => state.frame_scene = true,
                            "KeyL" if !key.ctrl_key() && !key.meta_key() && !key.alt_key() => {
                                state.next_landing = true;
                            }
                            "KeyV" => state.cycle_debug = true,
                            "KeyH" => state.toggle_ui = true,
                            "KeyC"
                                if !sculpt
                                    && !state.compact_controls
                                    && !key.ctrl_key()
                                    && !key.meta_key()
                                    && !key.alt_key() =>
                            {
                                state.walking = !state.walking;
                                state.jump = false;
                            }
                            "Space" if state.walking() => state.jump = true,
                            "KeyT" if !sculpt => state.edit_toggle = true,
                            "KeyX" => state.edit_swap = true,
                            "KeyM"
                                if sculpt
                                    && !key.ctrl_key()
                                    && !key.meta_key()
                                    && !key.alt_key()
                                    && !key
                                        .target()
                                        .and_then(|target| target.dyn_into::<Element>().ok())
                                        .is_some_and(|element| {
                                            matches!(
                                                element.local_name().as_str(),
                                                "input" | "select" | "textarea"
                                            )
                                        }) =>
                            {
                                state.symmetry_actions.push(crate::symmetry::Action::Toggle);
                            }
                            "KeyK"
                                if !sculpt
                                    && !key.ctrl_key()
                                    && !key.meta_key()
                                    && !key.alt_key()
                                    && !key.shift_key() =>
                            {
                                state.cut_pipe_toggle ^= true;
                            }
                            "KeyU"
                                if !sculpt
                                    && !key.ctrl_key()
                                    && !key.meta_key()
                                    && !key.alt_key() =>
                            {
                                state.smooth_brush_toggle ^= true;
                            }
                            "KeyZ" if key.shift_key() && sculpt => {
                                key.prevent_default();
                                state.redo = true;
                            }
                            "KeyZ" => {
                                if sculpt {
                                    key.prevent_default();
                                }
                                state.undo = true;
                            }
                            "KeyB"
                                if !sculpt
                                    && !key.ctrl_key()
                                    && !key.meta_key()
                                    && !key.alt_key() =>
                            {
                                state.shoot = true;
                            }
                            "BracketLeft" => state.brush_minus = true,
                            "BracketRight" => state.brush_plus = true,
                            "KeyF" if !state.compact_controls && !sculpt => {
                                if let Some(document) =
                                    web_sys::window().and_then(|window| window.document())
                                {
                                    if document.pointer_lock_element().is_some() {
                                        document.exit_pointer_lock();
                                    } else {
                                        lock_canvas.request_pointer_lock();
                                    }
                                }
                            }
                            _ => {}
                        }
                        if !key.ctrl_key() && !key.meta_key() && !key.alt_key() {
                            if let Some(preset) = brush_preset(&code) {
                                state.brush_preset = Some(preset);
                            }
                        }
                    }
                }
            }) as Box<dyn FnMut(web_sys::Event)>);
            window
                .add_event_listener_with_callback("keydown", closure.as_ref().unchecked_ref())
                .ok();
            closures.push(closure);
        }
        {
            let input = Rc::clone(&input);
            let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
                let Ok(key) = event.dyn_into::<KeyboardEvent>() else {
                    return;
                };
                let mut state = input.borrow_mut();
                let code = key.code();
                if matches!(code.as_str(), "ShiftLeft" | "ShiftRight")
                    && state
                        .shift_pressed_at
                        .take()
                        .is_some_and(|pressed_at| key.time_stamp() - pressed_at <= SHIFT_TAP_MS)
                {
                    state.shoot = true;
                }
                state.keys.remove(&code);
            }) as Box<dyn FnMut(web_sys::Event)>);
            window
                .add_event_listener_with_callback("keyup", closure.as_ref().unchecked_ref())
                .ok();
            closures.push(closure);
        }
        if let Some(document) = window.document() {
            {
                let input = Rc::clone(&input);
                let locked_document = document.clone();
                let lock_target = canvas.unchecked_ref::<Element>().clone();
                let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
                    let locked =
                        locked_document.pointer_lock_element().as_ref() == Some(&lock_target);
                    input.borrow_mut().set_pointer_locked(locked);
                }) as Box<dyn FnMut(web_sys::Event)>);
                document
                    .add_event_listener_with_callback(
                        "pointerlockchange",
                        closure.as_ref().unchecked_ref(),
                    )
                    .ok();
                closures.push(closure);
            }
            {
                let input = Rc::clone(&input);
                let closure = Closure::wrap(Box::new(move |_: web_sys::Event| {
                    input.borrow_mut().pointer_lock_error = true;
                }) as Box<dyn FnMut(web_sys::Event)>);
                document
                    .add_event_listener_with_callback(
                        "pointerlockerror",
                        closure.as_ref().unchecked_ref(),
                    )
                    .ok();
                closures.push(closure);
            }
            // Pointer lock reports motion as mousemove. pointermove also fires
            // but is ignored above while locked, so movement is counted once.
            {
                let input = Rc::clone(&input);
                let closure = Closure::wrap(Box::new(move |event: web_sys::Event| {
                    let Ok(mouse) = event.dyn_into::<MouseEvent>() else {
                        return;
                    };
                    input
                        .borrow_mut()
                        .add_look(mouse.movement_x() as f64, mouse.movement_y() as f64);
                }) as Box<dyn FnMut(web_sys::Event)>);
                document
                    .add_event_listener_with_callback("mousemove", closure.as_ref().unchecked_ref())
                    .ok();
                closures.push(closure);
            }
        }
    }

    InputHandlers {
        _closures: closures,
    }
}

/// Track the canvas' CSS size and which pointer controls use it.
pub fn watch_viewport(canvas: &HtmlCanvasElement, input: Rc<RefCell<Input>>) -> InputHandlers {
    let mut closures: Vec<Closure<dyn FnMut(web_sys::Event)>> = Vec::new();
    if let Some(window) = web_sys::window() {
        let canvas = canvas.clone();
        let query = format!("(max-width: {COMPACT_MAX_WIDTH}px), (any-pointer: coarse)");
        let media = window.match_media(&query).ok().flatten();
        let watched_media = media.clone();
        let update = move || {
            let compact = watched_media.as_ref().is_some_and(|media| media.matches());
            {
                let mut state = input.borrow_mut();
                state.viewport_height = f64::from(canvas.client_height());
                if state.compact_controls != compact {
                    state.cancel_pointer();
                    state.compact_controls = compact;
                    state.jump = false;
                }
            }
            let _ = canvas.toggle_attribute_with_force("data-compact-controls", compact);
            if compact {
                if let Some(document) = canvas.owner_document() {
                    if document.pointer_lock_element().as_ref() == Some(canvas.as_ref()) {
                        document.exit_pointer_lock();
                    }
                }
            }
        };
        update();
        let closure = Closure::wrap(
            Box::new(move |_: web_sys::Event| update()) as Box<dyn FnMut(web_sys::Event)>
        );
        let options = AddEventListenerOptions::new();
        options.set_passive(true);
        window
            .add_event_listener_with_callback_and_add_event_listener_options(
                "resize",
                closure.as_ref().unchecked_ref(),
                &options,
            )
            .ok();
        if let Some(media) = media {
            media
                .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref())
                .ok();
        }
        closures.push(closure);
    }
    InputHandlers {
        _closures: closures,
    }
}

/// Read `?key=value` from the page URL.
pub fn query_param(key: &str) -> Option<String> {
    let window = web_sys::window()?;
    let search = window.location().search().ok()?;
    let query = search.strip_prefix('?')?;
    for pair in query.split('&') {
        let Some((name, value)) = pair.split_once('=') else {
            continue;
        };
        if name == key {
            return js_sys::decode_uri_component(value).ok()?.as_string();
        }
    }
    None
}
