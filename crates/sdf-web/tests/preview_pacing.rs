// The viewer crate is Wasm-only. Run its timing policy on the host as well.
#[path = "../src/preview_pacing.rs"]
mod preview_pacing;

use preview_pacing::{EDIT_PLAN_MS, PreviewPacing};

#[test]
fn slow_callbacks_reduce_the_next_slice_then_recover() {
    let mut pacing = PreviewPacing::default();
    assert_eq!(pacing.plan_budget_ms(0.0), 8.0);
    assert_eq!(pacing.plan_budget_ms(6.0), 4.0);
    assert_eq!(pacing.plan_budget_ms(20.0), EDIT_PLAN_MS);
    pacing.finish_frame(18.0, true);
    assert_eq!(pacing.plan_budget_ms(0.0), EDIT_PLAN_MS);
    pacing.finish_frame(4.0, true);
    assert_eq!(pacing.plan_budget_ms(0.0), 3.0);
    for _ in 0..10 {
        pacing.finish_frame(6.0, true);
    }
    assert_eq!(pacing.plan_budget_ms(0.0), 8.0);
}

#[test]
fn timer_accounts_for_work_and_backs_off_on_queue_pressure() {
    let mut pacing = PreviewPacing::default();
    assert_eq!(pacing.finish_frame(3.0, true), 14);
    assert_eq!(pacing.finish_frame(9.0, true), 8);
    assert_eq!(pacing.finish_frame(9.0, false), 16);
    for _ in 0..11 {
        assert_eq!(pacing.finish_frame(9.0, true), 12);
    }
    assert_eq!(pacing.finish_frame(9.0, true), 11);
    for _ in 0..10 {
        assert_eq!(pacing.finish_frame(9.0, false), 16);
    }
    assert_eq!(pacing.finish_frame(6.0, true), 16);
}
