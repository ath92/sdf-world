use std::cell::RefCell;
use std::rc::Rc;

use sdf_core::{Aabb, Symmetry, Vec3};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use web_sys::{
    CanvasRenderingContext2d, Document, HtmlButtonElement, HtmlCanvasElement, HtmlInputElement,
};

use crate::{SculptView, element, input::Input};

#[derive(Clone, Copy)]
pub struct Settings {
    enabled: bool,
    axes: u8,
    origin: Vec3,
    pub guides: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            enabled: false,
            axes: 1,
            origin: Vec3::ZERO,
            guides: true,
        }
    }
}

#[derive(Clone, Copy)]
pub enum Action {
    Toggle,
    Axis(usize),
    Offset(usize, f64),
    Reset,
    Guides(bool),
}

impl Settings {
    pub fn snapshot(self) -> [f64; 6] {
        [
            self.enabled.into(),
            self.axes.into(),
            self.origin.x,
            self.origin.y,
            self.origin.z,
            self.guides.into(),
        ]
    }

    pub fn restore(v: &[f64]) -> Result<Self, String> {
        let origin = Vec3::new(v[2], v[3], v[4]);
        if !matches!(v[0], 0.0 | 1.0)
            || !matches!(v[5], 0.0 | 1.0)
            || !(0.0..=7.0).contains(&v[1])
            || v[1].fract() != 0.0
            || (v[0] == 1.0 && v[1] == 0.0)
            || origin.abs().max_element() > 1000.0
        {
            return Err("Invalid symmetry settings".into());
        }
        Ok(Self {
            enabled: v[0] == 1.0,
            axes: v[1] as u8,
            origin,
            guides: v[5] == 1.0,
        })
    }

    pub fn apply(&mut self, action: Action) {
        match action {
            Action::Toggle => {
                self.enabled = !self.enabled;
                if self.enabled && self.axes == 0 {
                    self.axes = 1;
                }
            }
            Action::Axis(axis) => {
                self.axes ^= 1 << axis;
                self.enabled = self.axes != 0;
            }
            Action::Offset(axis, value) if value.is_finite() => {
                self.origin[axis] = value.clamp(-1000.0, 1000.0);
            }
            Action::Offset(..) => {}
            Action::Reset => self.origin = Vec3::ZERO,
            Action::Guides(show) => self.guides = show,
        }
    }

    pub fn active(self) -> Symmetry {
        if self.enabled {
            Symmetry::new(self.axes, self.origin).expect("finite offsets")
        } else {
            Symmetry::default()
        }
    }

    pub fn label(self) -> String {
        if self.enabled {
            let axes: String = ['X', 'Y', 'Z']
                .into_iter()
                .enumerate()
                .filter_map(|(axis, name)| (self.axes & (1 << axis) != 0).then_some(name))
                .collect();
            format!("Symmetry {axes}")
        } else {
            "Symmetry off".into()
        }
    }
}

pub struct Controls {
    pub fold: HtmlButtonElement,
    enable: HtmlButtonElement,
    axes: [HtmlButtonElement; 3],
    offsets: [HtmlInputElement; 3],
    reset: HtmlButtonElement,
    guides: HtmlInputElement,
}

impl Controls {
    pub fn new(document: &Document, prefix: &str) -> Result<Self, JsValue> {
        let id = |suffix: &str| format!("{prefix}-symmetry{suffix}");
        Ok(Self {
            fold: element(document, &format!("{prefix}-fold-symmetry"))?,
            enable: element(document, &id(""))?,
            axes: [
                element(document, &id("-x"))?,
                element(document, &id("-y"))?,
                element(document, &id("-z"))?,
            ],
            offsets: [
                element(document, &id("-offset-x"))?,
                element(document, &id("-offset-y"))?,
                element(document, &id("-offset-z"))?,
            ],
            reset: element(document, &id("-reset"))?,
            guides: element(document, &id("-guides"))?,
        })
    }

    pub fn sync(&self, settings: Settings) {
        let pressed = |value| if value { "true" } else { "false" };
        let label = settings.label();
        let _ = self
            .fold
            .toggle_attribute_with_force("data-active", settings.enabled);
        let _ = self
            .fold
            .set_attribute("aria-label", &format!("{label}, settings"));
        self.fold.set_title(&format!("{label} (M toggles)"));
        let _ = self
            .enable
            .set_attribute("aria-pressed", pressed(settings.enabled));
        for (axis, button) in self.axes.iter().enumerate() {
            let _ = button.set_attribute("aria-pressed", pressed(settings.axes & (1 << axis) != 0));
            self.offsets[axis].set_value(&settings.origin[axis].to_string());
        }
        self.guides.set_checked(settings.guides);
    }

    pub fn wire(&self, input: &Rc<RefCell<Input>>) {
        let click = |button: &HtmlButtonElement, action| {
            let input = input.clone();
            let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                input.borrow_mut().symmetry_actions.push(action);
            });
            let _ =
                button.add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
            closure.forget();
        };
        click(&self.enable, Action::Toggle);
        click(&self.reset, Action::Reset);
        for (axis, button) in self.axes.iter().enumerate() {
            click(button, Action::Axis(axis));
            let input = input.clone();
            let offset = self.offsets[axis].clone();
            let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
                input
                    .borrow_mut()
                    .symmetry_actions
                    .push(Action::Offset(axis, offset.value_as_number()));
            });
            let _ = self.offsets[axis]
                .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
            closure.forget();
        }
        let input = input.clone();
        let guides = self.guides.clone();
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input
                .borrow_mut()
                .symmetry_actions
                .push(Action::Guides(guides.checked()));
        });
        let _ = self
            .guides
            .add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
        closure.forget();
    }
}

pub struct Overlay {
    canvas: HtmlCanvasElement,
    context: CanvasRenderingContext2d,
}

impl Overlay {
    pub fn new(document: &Document) -> Result<Self, JsValue> {
        let canvas: HtmlCanvasElement = element(document, "symmetry-overlay")?;
        let context = canvas
            .get_context("2d")?
            .ok_or("symmetry overlay context unavailable")?
            .dyn_into()?;
        Ok(Self { canvas, context })
    }

    pub fn hide(&self) {
        if !self.canvas.hidden() {
            self.canvas.set_hidden(true);
        }
    }

    pub fn draw(
        &self,
        view: SculptView,
        symmetry: Symmetry,
        guides: bool,
        pose: sdf_core::Mat4,
        bounds: Aabb,
        brush: Option<(Vec3, f64)>,
        subtract: bool,
    ) {
        if !symmetry.enabled() || (!guides && brush.is_none()) {
            self.hide();
            return;
        }
        if self.canvas.hidden() {
            self.canvas.set_hidden(false);
        }
        let (width, height) = view.canvas;
        let width_px = width.max(1.0) as u32;
        let height_px = height.max(1.0) as u32;
        if self.canvas.width() != width_px {
            self.canvas.set_width(width_px);
        }
        if self.canvas.height() != height_px {
            self.canvas.set_height(height_px);
        }
        let ctx = &self.context;
        ctx.clear_rect(0.0, 0.0, width, height);
        let (shown_width, shown_height) = if view.output.fill_viewport {
            (width, height)
        } else {
            let (w, h) = view.output.size;
            let scale = (width / f64::from(w)).min(height / f64::from(h));
            (f64::from(w) * scale, f64::from(h) * scale)
        };
        let camera = view.camera;
        let forward = (camera.target - camera.eye).normalize_or_zero();
        let right = forward.cross(camera.up).normalize_or_zero();
        let up = right.cross(forward);
        let focal = shown_height / (2.0 * (camera.fov_y * 0.5).tan());
        let project = |p: Vec3| {
            let offset = pose.transform_point3(p) - camera.eye;
            let depth = offset.dot(forward);
            (depth > 0.01).then(|| {
                (
                    width * 0.5 + focal * offset.dot(right) / depth,
                    height * 0.5 - focal * offset.dot(up) / depth,
                    focal / depth,
                )
            })
        };
        ctx.save();
        ctx.begin_path();
        ctx.rect(
            (width - shown_width) * 0.5,
            (height - shown_height) * 0.5,
            shown_width,
            shown_height,
        );
        ctx.clip();
        if guides && bounds.is_finite() {
            let colors = [
                "rgba(255,120,112,0.65)",
                "rgba(140,224,145,0.65)",
                "rgba(115,170,255,0.65)",
            ];
            let extent = bounds.size().max_element() * 0.55;
            for axis in 0..3 {
                if symmetry.axes() & (1 << axis) == 0 {
                    continue;
                }
                let mut centre = bounds.center();
                centre[axis] = symmetry.origin()[axis];
                let u = (axis + 1) % 3;
                let v = (axis + 2) % 3;
                let corners: Option<Vec<_>> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                    .into_iter()
                    .map(|(a, b)| {
                        let mut p = centre;
                        p[u] += a * extent;
                        p[v] += b * extent;
                        project(p)
                    })
                    .collect();
                let Some(corners) = corners else {
                    continue;
                };
                ctx.set_stroke_style_str(colors[axis]);
                ctx.set_line_width(1.0);
                ctx.begin_path();
                ctx.move_to(corners[0].0, corners[0].1);
                for &(x, y, _) in &corners[1..] {
                    ctx.line_to(x, y);
                }
                ctx.close_path();
                ctx.stroke();
            }
        }
        if let Some((point, radius)) = brush {
            ctx.set_stroke_style_str(if subtract {
                "rgba(255,177,143,0.85)"
            } else {
                "rgba(245,233,218,0.85)"
            });
            ctx.set_line_width(1.4);
            let dashes = js_sys::Array::of2(&JsValue::from_f64(4.0), &JsValue::from_f64(3.0));
            let _ = ctx.set_line_dash(&dashes);
            let mut shown = vec![point];
            for mask in symmetry.reflections().skip(1) {
                let p = symmetry.reflect_point(point, mask);
                if shown.iter().any(|other| other.distance(p) < 1e-8) {
                    continue;
                }
                shown.push(p);
                if let Some((x, y, scale)) = project(p) {
                    ctx.begin_path();
                    let _ = ctx.arc(
                        x,
                        y,
                        (radius * scale).clamp(2.5, 1000.0),
                        0.0,
                        std::f64::consts::TAU,
                    );
                    ctx.stroke();
                }
            }
        }
        ctx.restore();
    }
}
