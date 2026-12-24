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

#[test]
fn longer_sculpt_histories_defer_fine_work_but_keep_small_details_atomic() {
    use preview_pacing::sculpt_edit_min_cells;
    assert_eq!(sculpt_edit_min_cells(0), 32_768);
    assert_eq!(sculpt_edit_min_cells(8), 32_768);
    assert_eq!(sculpt_edit_min_cells(64), 4_096);
    assert_eq!(sculpt_edit_min_cells(128), 3_072);
    assert_eq!(sculpt_edit_min_cells(usize::MAX), 3_072);
}

#[test]
fn small_coarse_edits_can_use_workers_after_long_strokes() {
    use preview_pacing::edit_offload_min_cells;
    assert_eq!(edit_offload_min_cells(0), 512);
    assert_eq!(edit_offload_min_cells(64), 512);
    assert_eq!(edit_offload_min_cells(128), 256);
    assert_eq!(edit_offload_min_cells(512), 64);
    assert_eq!(edit_offload_min_cells(usize::MAX), 64);
}

#[test]
fn model_preview_backs_off_on_saturation_and_recovers_gradually() {
    let mut resolution = preview_pacing::ModelResolution::default();
    let initial = resolution.budget();
    resolution.observe(30.0, true);
    assert_eq!(resolution.budget(), initial);
    resolution.observe(28.0, true);
    let reduced = resolution.budget();
    assert!(reduced < initial);
    for _ in 0..19 {
        resolution.observe(17.0, true);
    }
    assert_eq!(resolution.budget(), reduced);
    resolution.observe(17.0, true);
    assert_eq!(resolution.budget(), initial);
    resolution.observe(17.0, false);
    assert_eq!(resolution.budget(), reduced);
    for _ in 0..200 {
        resolution.observe(50.0, false);
    }
    let floor = resolution.budget();
    assert!(floor > 0 && floor < reduced);
    for _ in 0..200 {
        resolution.observe(17.0, true);
    }
    assert!(resolution.budget() > initial);
}

#[test]
fn navigation_reacts_to_separate_stalls_and_restores_the_still_view() {
    let mut quality = preview_pacing::NavigationResolution::default();
    for ready in [false, false, true, false, false, true] {
        assert_eq!(quality.height(540, true, ready, 16.7), 540);
    }
    assert_eq!(quality.height(540, true, false, 16.7), 432);
    assert_eq!(quality.height(720, true, true, 16.7), 432);
    assert_eq!(quality.height(720, false, true, 16.7), 720);
    assert_eq!(quality.height(540, true, true, 16.7), 540);
    for _ in 0..3 {
        assert_eq!(quality.height(540, true, false, 16.7), 540);
        for _ in 0..12 {
            assert_eq!(quality.height(540, true, true, 16.7), 540);
        }
    }
    for _ in 0..8 {
        for ready in [false, true] {
            assert_eq!(quality.height(320, true, ready, 16.7), 320);
        }
    }
}

#[test]
fn navigation_backoff_handles_synchronous_present_stalls() {
    let mut quality = preview_pacing::NavigationResolution::default();
    // Ignore time before the first camera frame, then react to two slow presents.
    assert_eq!(quality.height(720, true, true, 80.0), 720);
    assert_eq!(quality.height(720, true, true, 40.0), 720);
    assert_eq!(quality.height(720, true, true, 40.0), 540);
    for _ in 0..20 {
        quality.height(720, true, true, 35.0);
    }
    assert_eq!(quality.height(720, true, true, 35.0), 360);
    assert_eq!(quality.height(720, false, true, 35.0), 720);
}
