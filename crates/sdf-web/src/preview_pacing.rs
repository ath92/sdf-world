//! Per-gesture feedback for the browser's cooperative planner and timer.
//! All inputs are wall-clock observations. GPU timestamps are optional in WebGPU.

/// Keep the default edit slice available even on a busy frame.
pub(crate) const EDIT_PLAN_MS: f64 = 2.0;
const MAX_PLAN_MS: f64 = 8.0;
const CALLBACK_TARGET_MS: f64 = 10.0;
const TARGET_PERIOD_MS: f64 = 1000.0 / 60.0;
const MIN_DELAY_MS: i32 = 8;
pub(crate) const FRAME_DELAY_MS: i32 = 16;

pub(crate) struct PreviewPacing {
    plan_ms: f64,
    extra_delay_ms: i32,
    consecutive_presents: u8,
}

impl Default for PreviewPacing {
    fn default() -> Self {
        Self {
            plan_ms: MAX_PLAN_MS,
            extra_delay_ms: 0,
            consecutive_presents: 0,
        }
    }
}

impl PreviewPacing {
    /// Leave room for input handling and other work already done in this callback.
    pub(crate) fn plan_budget_ms(&self, elapsed_ms: f64) -> f64 {
        (CALLBACK_TARGET_MS - elapsed_ms).clamp(EDIT_PLAN_MS, self.plan_ms)
    }

    /// The timer starts *after* the callback. Allow more time for a saturated
    /// GPU immediately, then probe a shorter interval only after sustained success.
    pub(crate) fn finish_frame(&mut self, work_ms: f64, presented: bool) -> i32 {
        // Reduce the next slice by the overrun. Recover by at most 1 ms/frame.
        self.plan_ms = (self.plan_ms + (CALLBACK_TARGET_MS - work_ms).min(1.0))
            .clamp(EDIT_PLAN_MS, MAX_PLAN_MS);
        if !presented {
            self.extra_delay_ms = (self.extra_delay_ms + 4).min(FRAME_DELAY_MS - MIN_DELAY_MS);
            self.consecutive_presents = 0;
            return FRAME_DELAY_MS;
        }
        if self.extra_delay_ms > 0 {
            self.consecutive_presents += 1;
            if self.consecutive_presents == 12 {
                self.extra_delay_ms -= 1;
                self.consecutive_presents = 0;
            }
        }
        let delay = (TARGET_PERIOD_MS - work_ms).round() as i32;
        (delay.max(MIN_DELAY_MS) + self.extra_delay_ms).min(FRAME_DELAY_MS)
    }
}
