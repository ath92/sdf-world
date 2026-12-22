//! Experimental clipmap controls shared by desktop and touch sculpting.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use web_sys::{Document, HtmlElement, HtmlInputElement, HtmlSelectElement};

use crate::{
    element,
    input::{Input, query_param},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExtraLod {
    #[default]
    Off,
    Always,
    Idle,
}

impl ExtraLod {
    fn parse(value: &str) -> Self {
        match value {
            "always" => Self::Always,
            "idle" => Self::Idle,
            _ => Self::Off,
        }
    }

    fn value(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Always => "always",
            Self::Idle => "idle",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub finer_baseline: bool,
    pub extra: ExtraLod,
    pub idle_delay: Duration,
    pub baseline_distance: f64,
    pub extra_distance: f64,
}

impl Settings {
    pub fn from_query() -> Self {
        Self {
            finer_baseline: query_param("lod_bias").as_deref() == Some("1"),
            extra: ExtraLod::parse(&query_param("lod_extra").unwrap_or_default()),
            idle_delay: Self::delay(&query_param("lod_idle_ms").unwrap_or_default()),
            baseline_distance: Self::distance(
                &query_param("lod_bias_distance").unwrap_or_default(),
            ),
            extra_distance: Self::distance(&query_param("lod_extra_distance").unwrap_or_default()),
        }
    }

    fn delay(value: &str) -> Duration {
        let millis = match value {
            "150" => 150,
            "1000" => 1000,
            _ => 400,
        };
        Duration::from_millis(millis)
    }

    fn distance(value: &str) -> f64 {
        value
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite() && *value >= 0.0)
            .unwrap_or(0.0)
    }

    /// Disable finer windows when the centre-ray hit is beyond the selected
    /// distance. A 15% exit hysteresis avoids unloading/reloading near a limit.
    pub fn distance_held_levels(self, distance: Option<f64>, previous: u32) -> u32 {
        let within = |limit: f64, held: bool| {
            limit == 0.0
                || distance
                    .is_some_and(|distance| distance <= limit * if held { 1.0 } else { 1.15 })
        };
        let total = self.extra_levels();
        if self.finer_baseline && !within(self.baseline_distance, previous >= total) {
            return total;
        }
        if self.extra != ExtraLod::Off && !within(self.extra_distance, previous > 0) {
            return 1;
        }
        0
    }

    pub fn extra_levels(self) -> u32 {
        u32::from(self.finer_baseline) + u32::from(self.extra != ExtraLod::Off)
    }

    pub fn region_levels(self) -> u32 {
        1 + u32::from(self.extra != ExtraLod::Off)
    }

    pub fn same_layout(self, other: Self) -> bool {
        self.extra_levels() == other.extra_levels() && self.region_levels() == other.region_levels()
    }
}

pub struct Controls {
    baseline: HtmlSelectElement,
    extra: HtmlSelectElement,
    delay: HtmlSelectElement,
    baseline_distance: HtmlInputElement,
    extra_distance: HtmlInputElement,
    apply: HtmlElement,
    view: HtmlElement,
    pub status: HtmlElement,
    pub stats: HtmlElement,
}

impl Controls {
    pub fn new(document: &Document) -> Result<Self, JsValue> {
        let panel: HtmlElement = element(document, "sculpt-lod-panel")?;
        panel.set_hidden(query_param("lod_controls").as_deref() != Some("1"));
        Ok(Self {
            baseline: element(document, "sculpt-lod-bias")?,
            extra: element(document, "sculpt-lod-extra")?,
            delay: element(document, "sculpt-lod-delay")?,
            baseline_distance: element(document, "sculpt-lod-bias-distance")?,
            extra_distance: element(document, "sculpt-lod-extra-distance")?,
            apply: element(document, "sculpt-lod-apply")?,
            view: element(document, "sculpt-lod-view")?,
            status: element(document, "sculpt-lod-status")?,
            stats: element(document, "sculpt-lod-stats")?,
        })
    }

    pub fn sync(&self, settings: Settings) {
        self.baseline
            .set_value(if settings.finer_baseline { "1" } else { "0" });
        self.extra.set_value(settings.extra.value());
        self.baseline_distance
            .set_value(&settings.baseline_distance.to_string());
        self.extra_distance
            .set_value(&settings.extra_distance.to_string());
        self.delay
            .set_value(&settings.idle_delay.as_millis().to_string());
    }

    pub fn set_level_view(&self, enabled: bool) {
        let _ = self
            .view
            .set_attribute("aria-pressed", if enabled { "true" } else { "false" });
    }

    pub fn wire(&self, input: &Rc<RefCell<Input>>) {
        let toggle_input = Rc::clone(input);
        let toggle = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            toggle_input.borrow_mut().lod_level_toggle = true;
        });
        let _ = self
            .view
            .add_event_listener_with_callback("click", toggle.as_ref().unchecked_ref());
        toggle.forget();
        let baseline = self.baseline.clone();
        let extra = self.extra.clone();
        let delay = self.delay.clone();
        let baseline_distance = self.baseline_distance.clone();
        let extra_distance = self.extra_distance.clone();
        let input = Rc::clone(input);
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
            input.borrow_mut().lod_request = Some(Settings {
                finer_baseline: baseline.value() == "1",
                extra: ExtraLod::parse(&extra.value()),
                idle_delay: Settings::delay(&delay.value()),
                baseline_distance: Settings::distance(&baseline_distance.value()),
                extra_distance: Settings::distance(&extra_distance.value()),
            });
        });
        let _ = self
            .apply
            .add_event_listener_with_callback("click", closure.as_ref().unchecked_ref());
        closure.forget();
    }
}
