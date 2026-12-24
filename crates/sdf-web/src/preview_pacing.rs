//! Sculpt preview thresholds and feedback for the browser's planner and timer.

/// A fine brick can revisit the authored history for occupancy, active edits
/// and bounds. Budget one 64³ level's worth of cell/edit pairs. Keep a
/// 25 cm brush atomic on Clay Sphere even in a long session. Below
/// this floor a coarse pass and its fine refill cost more than a single bake.
pub(crate) fn sculpt_edit_min_cells(edits: usize) -> usize {
    (64 * 64 * 64 / edits.max(1)).clamp(3_072, 32_768)
}

/// Short histories can plan small edits on the caller. As the cost per cell
/// grows, move even small brushes and coarse remainders onto the workers.
pub(crate) fn edit_offload_min_cells(sculpt_edits: usize) -> usize {
    (32_768 / sculpt_edits.max(1)).clamp(64, 512)
}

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

/// Sample budgets include border texels and workgroup padding. Back off
/// faster than we grow, and ignore isolated misses to keep the grid stable.
#[derive(Default)]
pub(crate) struct ModelResolution {
    level: i8,
    good: u8,
    slow: u8,
}

impl ModelResolution {
    pub fn budget(&self) -> u32 {
        [48_000, 60_000, 78_000, 98_000, 122_000][(self.level + 2) as usize]
    }

    pub fn observe(&mut self, interval_ms: f64, ready: bool) {
        if !ready || interval_ms > 23.0 {
            self.good = 0;
            self.slow += if ready { 1 } else { 2 };
            if self.slow >= 2 {
                self.level = (self.level - 1).max(-2);
                self.slow = 0;
            }
        } else {
            self.slow = 0;
            if interval_ms < 20.5 {
                self.good += 1;
                if self.good >= 20 {
                    self.level = (self.level + 1).min(2);
                    self.good = 0;
                }
            } else {
                self.good = 0;
            }
        }
    }
}

/// Only change the ray count after repeated misses within one navigation
/// gesture. A bake already in flight can block the first frame, even when
/// rendering the moving view itself is cheap.
#[derive(Default)]
pub(crate) struct NavigationResolution {
    limit: Option<u32>,
    misses: u8,
    good: u8,
    submitted: bool,
}

impl NavigationResolution {
    pub fn height(&mut self, height: u32, active: bool, ready: bool, interval_ms: f64) -> u32 {
        if !active {
            *self = Self::default();
            return height;
        }
        // Some browsers block in present instead of reporting a full queue.
        // Count at most one miss per submitted frame, even on repeated polls.
        if self.submitted && (!ready || interval_ms > 25.0) {
            self.good = 0;
            self.misses += 1;
            if self.misses == 2 {
                let current = self.limit.unwrap_or(height).min(height);
                self.limit = Some((current * 4 / 5).clamp(360, 540));
                self.misses = 0;
            }
        } else if ready {
            self.good = self.good.saturating_add(1);
            if self.good >= 12 {
                self.misses = 0;
            }
        }
        self.submitted = ready;
        self.limit.unwrap_or(height).min(height)
    }
}
