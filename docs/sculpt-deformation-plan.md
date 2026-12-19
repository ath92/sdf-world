# Sculpt deformation implementation and handoff

The browser viewer is the primary target. Baseline is c4834a0. Keep this file current when taking over. Check the working tree for uncommitted changes before editing. The unrelated .mesh-csg-impl directory is outside this effort.

## Goal and constraints

Move existing geometry and its materials in Sculpt with Grab (Pinch/Expand remain implemented but are no longer exposed in the shelf). Add/Subtract uses the world viewer's per-dab sphere brush (each dab is an independent edit and undo step); retain accurate picking and streaming. Keep work for a fixed area independent of the number of previous deformation gestures there. Never replay the full history on every sample. Measure performance in the browser. The earlier synthetic WebGPU timings are motivation only.

## Design

1. A stroke specifies a smooth compact inverse coordinate map. Grab follows the cursor in a plane fixed at press, with bounded displacement. Pinch and inverse Expand scale tangential coordinates around the picked normal. Preserve identity outside support. Limit the displacement gradient, including for large pointer jumps. An active drag always derives from its press snapshot. Skip no-ops.
2. Keep a sparse, immutable world-space inverse displacement field, independent of clipmap residency. Use 16³ samples per copy-on-write brick, signed spatial keys, trilinear interpolation across seams and zero for absent samples. Start at 0.025 m spacing; the 16×-scale authored examples use an 8× coarse lattice with a proportionally scaled deformation brush radius. Maintain up to ten recent maps, newest evaluated first. On consolidation resample the existing inverse field at the result of the recent maps, adding the resulting offset to the new map displacement. Do this only over affected sample regions, including a one-cell interpolation halo. Store conservative displacement and gradient bounds. Undo can share untouched bricks. The viewer commits every deformation stroke consolidated, so published scene fields have no recent maps; the ten-map cap bounds only live previews and other callers.
3. Attach one shared field to each group of CSG operands already present at the time of a deformation. A new CSG operand starts undeformed. A later warp composes into each distinct field once, never stacking wrappers. This keeps cost bounded with repeated warps. Alternating CSG and warp strokes can create more groups, at most one per operand. A brush changes neither palette nor CSG operators. Store field snapshots separately from CSG history. The same inverse map feeds scene evaluation, planner intervals, GPU baking, material evaluation and picking.
4. Dirty the union of old and new stroke support and any resampled regions. Use geometric dirty projection for changes with no CSG proof. Invalidate incompatible caches and worker requests. Prefer conservative serial planning over a stale worker result. Keep the surface safe to march using conservative gradient bounds, and keep the committed field's global bound near the sampled-lattice value by consolidating before publication. Test moved material, empty destination cells, undo after consolidation and camera movement.
5. The first implementation keeps lattice composition authoritative in Rust/Wasm so picking, planning and GPU rendering see the same version without synchronous readback. GPU evaluates the packed sparse fields in the existing clipmap path. Profile CPU composition and uploads before adding a separate GPU compute writer. A GPU writer must preserve CPU parity, bounds and snapshot semantics. Track this explicitly below.

## Work and ownership

- [x] Inspect current Sculpt, edit history, material and clipmap paths. Establish acceptance criteria and interfaces.
- [x] Core agent — sparse field, bounded recent operations, local consolidation, bounds, numerical and seam tests. Owns crates/sdf-core/src/deform.rs.
- [x] GPU agent — pack shared fields once per corpus, evaluate on WebGPU for bake and hit shading, test CPU packed parity and shader validation. Owns crates/sdf-gpu.
- [x] Viewer agent — shelf, gesture tracking, undo/redo integration, touch/keyboard behaviour, material and cursor hints. Owns crates/sdf-web/src/lib.rs, input.rs, web/index.html and web/sculpt.css.
- [x] Integration — scene wrapper, inverse intervals in the occupancy planner, conservative picking, grouped revision snapshots, support-only dirty projection and mixed CSG restoration. Core all-targets check passed; the integrated tests and the 2026-12-17 verification below cover this path.
- [x] Prevent stale browser workers from planning a deformed generated base. Workers now carry sparse fields and cache lattices by content fingerprint, so proof-seeded local edits in deformed scenes offload normally; pure deformation-change revisions still use their geometric box-seed path, which the current worker-target protocol does not cover.
- [x] Initial field, packed GPU representation and browser gesture handling are present in the working tree. Agent-level verification and final integration are complete.
- [x] Review the integrated diff. Fixed queued undo/redo versus new-press ordering, recursive deformation detection, and stale-snapshot reporting; added a 39-warp picker regression and keyboard undo/redo coverage to the browser smoke.
- [x] Diagnose continuous-drag latency. Gave pure foreground edits their own per-step cell budget while keeping the cooperative edit deadline; added `perf_edit_cells`; measured and documented the remaining GPU rebake limit on heavy examples.
- [x] Diagnose cursor-hover long tasks on a regular Sphere with many primitives and deformations. Commit each deformation consolidated so the picker's global Lipschitz bound stays at the lattice value; add `cursor-pick` perf samples and verify with a complex-scene hover test.
- [x] Benchmark smooth additions before and after Grab deformation. Added `scripts/sculpt_addition_bench.mjs` and `crates/sdf-core/examples/sculpt_addition_bench.rs`; measured the append-proof dirty-cell amplification and isolated the next fixes to sample-tight published bounds or worker field transport.
- [x] Use GPU-baked per-brick sample extrema in the stored-sample append dominance proof. Extended clipmap brick metadata with exact sample min/max, added generation-gated nonblocking readback with one-time seeding for a scene's first field, and verified with unit, GPU and browser tests.
- [x] Carry sparse deformation fields and recent-map stacks in the browser edit-worker protocol. Workers cache lattices by content fingerprint, wrap cached base and authored suffix nodes, and leave field-free caches untouched. A 512-target offload threshold keeps tiny edits local. Verified with the core field round trip, a field-carrying external-worker/serial planning parity test, and an end-to-end worker-on/off render comparison with zero differing pixels.
- [x] Make the serial `sculpt_addition_bench.rs` mirror the browser's dominance proof by seeding CPU-evaluated per-brick sample extrema for bricks intersecting the deformation support, reporting setup time separately. The 18-Grab centre probe now reports 781 dirty bricks, 5 plan slices and 4.4–4.6 ms plan time instead of the continuous-fallback 3,812 and 19 slices; CPU sampling of the 5,801 bricks took about 1.55–1.65 s of setup.
- [x] Extend coarse-first publication to deformation-only revisions with a dedicated 4,096-cell threshold (`perf_progressive_deformation_cells` override), keeping ordinary 25–30 cm pulls atomic. Same-build A/B reduced immediate edit latency and fine bakes substantially; a core test covers the all-deform Batch transition and fine-region refill. See the large-brush section for the full-convergence and slot-headroom limits.
- [x] Throttle stale deformation preview revisions before the L0 hold. The viewer drops pointer samples while a preview revision or its unresolved fine regions are in flight, queues only the latest target when ready, and still commits on release (`perf_deform_preview_throttle=0` restores the previous pipeline). Same-build A/B: 80 cm/100 px accepted previews 6 → 2 and max edit latency 138 → 36 ms; a 1.5 s large drag accepted 31 → 9 previews and 188 → 38 ms; ordinary short 30 cm gestures were unchanged. Final converged render matched pixel-for-pixel.
- [x] Hold finest-level refill until release during deformation gestures, then keep coarse previews alive while it is held and space them by 400 ms. The hold is enabled by default for evaluation (`perf_hold_l0_until_release=0` restores per-preview fine refill). It cuts accepted preview targets by up to about half and defers all L0 refills to release; final convergence improved on Terracotta but was within run noise on the 80 cm Clay and 1.5 s drag cases.
- [x] Add a `sculpt_stroke=spheres` diagnostic A/B switch for sculpt strokes (click and drag) and compare it with the default capsule tube in the addition benchmark. Sphere clicks reduce plan cells by about 11% after 18 Grabs but do not improve median latency; for this click-addition workload the capsule geometry is not the main cause of the slowdown. Superseded by the per-dab brush below; the switch and flag were removed.
- [x] Replace the single growing tube edit with the world viewer's per-dab sphere brush. Each press or drag dab is appended as its own sphere edit and undo step; Grab/Pinch/Expand keeps one undo entry per gesture. Drag work no longer grows with the length of the gesture because the proof only sees the new sphere instead of a re-replaced union of every prior capsule. The sculpt `sculpt_stroke` query parameter, geometry switch and debug global were removed, and `scripts/sculpt_addition_bench.mjs` no longer takes `--sculpt-stroke`.
- [x] Trim the sculpt shelf to one equal-width icon row for Add, Subtract and Grab. Pinch and Expand are no longer selectable from the UI; their deformation code and undo snapshots remain. The browser smoke asserts the three icon buttons and exercises Grab only.
- [x] Verify native and Wasm builds, tests, browser visual changes, undo/redo, subsequent CSG, material, consolidation, streaming and input responsiveness. Update viewer documentation and record actual results here.
- [x] Follow up on remaining bottlenecks, precision, memory use, GPU composition and worker support based on measurements. Leave reproducible next steps for anything outstanding.
- [x] Skip already unresolved fine boxes during every held preview, adapt the browser's planning slice and timer, and measure distinct submitted previews with `scripts/sculpt_preview_bench.mjs`. See [Live preview cadence](#live-preview-cadence) for the current behavior and browser comparisons.
- [x] Compare the [GPU volume preview](#gpu-volume-preview) with adaptive previews, including immediate motion, return to press and release.

## Interfaces for parallel work

- Core exports sdf_core::{Warp, DeformField}. Warp is Copy. Warp::grab(center: Vec3, radius: f64, delta: Vec3) and Warp::pinch(center: Vec3, radius: f64, normal: Vec3, strength: f64) return Option<Warp>. Positive strength pinches, negative expands. Warp::support() -> Aabb. DeformField::default(), with_lattice_scale(scale: u32) -> Self, spacing(&self) -> f64, appended(&self, warp: Warp) -> Self, preview(&self, warp: Warp) -> Self, consolidated(&self) -> Self, needs_consolidation(&self) -> bool, map(&self, p: Vec3) -> Vec3, source_bounds(&self, domain: &Aabb) -> Aabb, changed_regions(&self, other: &Self) -> Vec<Aabb>, max_displacement(&self) -> f64, lipschitz(&self) -> f64, fingerprint(&self) -> u64, lattice_fingerprint(&self) -> u64, support(&self) -> Aabb, pending_support(&self) -> Aabb, recent(&self) -> &[Warp], bricks(&self) -> iterator of (signed key, samples), encode_lattice_words(&self) -> Vec<u32>, decode_lattice_words(&[u32]), encode_recent_words(&self) -> Vec<u32>, with_recent_words(&self, &[u32]). `EditList::replace_node` is public for wrapping cached base nodes. Core and GPU coordinate packing directly. Core exposes read-only brick and warp data to GPU. The authored sculpt examples use an 8× lattice scale and the viewer scales their effective deformation brush radius by the same factor; Grab now allows a pull of up to half an effective radius (radius 0.5) and Pinch/Expand up to strength 0.7, keeping both displacement gradients below one.
- Scene wrapper is Node::Deform { field: std::sync::Arc<DeformField>, child: Box<Node> } at each affected operand root. Scene evaluation and `Node::trace_deformed` use the same inverse map; `Node::interval` uses `source_bounds`. GPU clipmap corpus unwraps it before tape compilation and maps p via a shared field record. Unsupported non-clipmap compilers must fail explicitly.
- EditSession::deformation(&self) -> DeformationState, EditSession::set_deformation(&mut self, state: DeformationState) -> bool, DeformationState::appended(&self, warp: Warp) -> Self, preview(&self, warp: Warp) -> Self, consolidated(&self) -> Self, needs_consolidation(&self) -> bool. State is Clone, Debug. Start from the press state on every preview. Hold the tenth map analytic during a drag; on release the viewer commits the preview, adds the final warp, and folds every group's recent maps with `consolidated`, so every committed scene field has no recent maps. This keeps the global Lipschitz bound used by picking at the sampled-lattice level; the core's ten-map cap still applies to previews and other callers. `set_deformation` returns false without changing anything when the snapshot no longer covers the operand list; the viewer keeps undo/redo entries rather than queueing a mismatched revision. Queue session.freeze() as for CSG edits. Viewer stores before/after state in stroke undo/redo entries. No CSG handles or session.undo() for deformations. `Node::has_deformation` detects a field anywhere in a subtree, so nested wrappers cannot bypass static-base and field-ignorant cache gates; the clipmap tape compiler still supports only the operand-root wrapper and rejects a nested one explicitly. The browser worker wire now carries operand-root fields instead of rejecting the revision.
- Clipmap sample bounds: `ClipmapStream::{slot_sample_bounds, sample_bounds_count, slot_generation, published_slot_tokens, apply_sample_bounds}`. Entries carry `(slot, generation, f32 min, f32 max)` and are widened by 1e-4 before use; stale generations and slots without continuous bounds are rejected. `ClipmapRenderer` seeds every published slot when a scene's corpus first contains a deformation, then queues edit/camera bakes while the field is present. The clipmap `BrickMeta` is now 48 bytes with `sample_min`/`sample_max` at byte offsets 32/36; the clipmap bake keeps its existing storage bindings and the separate brickmap metadata stays 32 bytes. Workers do not need the sample-bound table: the dominance proof and target selection finish on the main thread before cells are offloaded, and workers receive the exact fields and recent maps needed to rebuild occupancy, active lists and field bounds.
- Coarse-first edits: `ClipmapStream::{set_progressive_edit_min_cells, set_progressive_deformation_min_cells}` and the matching `ClipmapRenderer` setters. The CSG threshold is 32,768 in Sculpt. The deformation threshold is 4,096 and applies to all-deform revisions (Local and Batch); the existing global threshold remains the fallback for local all-deform revisions when no deformation threshold is set. The viewer overrides via `perf_progressive_cells` and `perf_progressive_deformation_cells` (`perf_progressive=0` disables both).
- Preview throttle and L0 hold: `ClipmapStream::{pending_revision, queued_revisions, has_unresolved_regions, set_hold_fine_regions, holds_fine_regions}`. The viewer sets the finest-level hold at deformation start and clears it at gesture finish; while held, the ordinary region scheduler and its brush-priority path skip L0. The throttle drops deformation pointer samples while an edit is pending or queued; outside a hold it also waits for unresolved regions, while during a hold it spaces coarse previews by `perf_deform_preview_interval_ms` (default 400 ms). Release commits bypass the throttle. `perf_hold_l0_until_release=0` restores per-preview fine refill; `perf_deform_preview_throttle=0` restores the earlier one-queued-preview behavior.
- Edit-worker field wire: `BrowserEditWorker` sends `[Float64Array, Uint32Array]` to each worker. The Float64 request carries the field IDs and shape tags for cached base and authored suffix nodes (spheres, sphere chains and capsule tubes). The u32 payload carries the referenced lattice fingerprints, missing lattice words, and each field's raw fingerprint plus recent warp stack. `BrowserEditWorker` keeps the referenced lattice-ID set per worker and updates it only for field-bearing requests; the worker mirrors that cache and leaves it untouched for field-free requests. `ClipmapStream::set_edit_offload_min_cells(cells)` (default 0) keeps smaller edits on the caller; `BrowserEditWorker` sets it to 512 and keeps `MIN_CELLS_PER_WORKER = 256` shard granularity. Purely field-free requests still send the small 12-byte field header per shard.
- Lead edits this checklist as work lands. Agents report tests, unresolved assumptions and remaining risks to the lead.

## Verification checklist

- [x] Identity and falloff, negative brick coordinates, interpolation, bounded history, conservative interval containment, ordered material and CSG, restored revisions.
- [x] Browser release build. Verify no WebGPU errors, no dropped scalar or material changes on publication, off-surface orbit and one undo per gesture.
- [x] Browser workloads on Clay Sphere and an authored example. Compare repeated same-area gestures across consolidation, latency and frame pacing. Report limitations separately from measured results.


## Verification log

- Integrated core and initial Wasm checks passed. Seven lattice unit tests and 18 integration tests (sculpt_deformation plus clipmap_stream_edits) passed. Coverage includes moved copper, add/cut ordering, undo/redo with recreated handles, cancellation, picking, the tenth edit, and newly occupied streamed cells matching a fresh plan.
- GPU agent reported packed sample parity and Naga validation. Native Metal matched the moved material on all 85 pixels whose material changed, and all 3,861 visible pixels met the field residual test.
- A preview at the tenth operation could repeatedly consolidate an entire batch during one drag. Split preview from commit so the resampling cost is paid once on release. The integrated viewer now retains ten maps for previews and consolidates on release.
- First Chrome 159 WebGPU runs at 1280×720 passed on Clay Sphere and Terracotta Portrait. The smoke sequence applied a copper dab, a stationary no-op, 12 deformations with held previews at 1 and 10, undo/redo, a cut and its undo. The Clay Sphere tenth release took 153 ms to submit in the initial run. Treat this as a latency lead, not a steady-state result. The current measurements are under Results below.
- Review found the static-prefix dominance cache assumed immutable base geometry. Mapped revisions now bypass it and release old planner-held lattice references at rebind. Retest after these fixes and GPU coordinate reuse.

## Results

Date: 2026-12-17. Release Wasm, headless Chrome 159.0.8154.60 with WebGPU on an Apple M4 Pro (24 GB), 1280×720. Three timed `--sculpt-deform --warps 12` runs each on Clay Sphere (`?scene=sculpt&perf=1`) and Terracotta Portrait (`?scene=sculpt_portrait&perf=1`), plus one 30-warp Clay Sphere run. The smoke checks Undo/Redo through both the shelf buttons and `Z`/`Shift+Z`; its final version also dispatches undo and a fresh Grab press in the same task, and that race check passed on both scenes. Every run passed the gesture, undo/redo, cut + undo, off-surface orbit and rendered-patch assertions with no page exception, console error or WebGPU validation error. The captured images are [sculpt_deform_clay.png](../artifacts/sculpt_deform_clay.png) and [sculpt_deform_portrait.png](../artifacts/sculpt_deform_portrait.png).

The gesture timings in the table below predate the Strength control, the
authored-example coarse lattice/brush scaling and the per-stroke consolidated
commits all added later in the working tree. After the latest changes the
`--sculpt-deform` smoke measured Clay Sphere previews at 22–23 ms with release
commits at 22–41 ms (release-to-submit 40–62 ms), and Terracotta Portrait
previews at 43–62 ms with release commits at 82–121 ms (release-to-submit
100–143 ms). The table remains as history; see the latency sections below for
the current findings.

| Operation, `edit-to-submit` | Clay Sphere | Terracotta Portrait |
| --- | --- | --- |
| Ordinary Grab/Pinch/Expand | 38–59 ms | 3.1–5.0 ms (one 10.8 ms) |
| Tenth held preview | 59–60 ms | 2.8–3.4 ms |
| Tenth release commit | 99–101 ms | 8.2–9.5 ms |
| Release-to-submit, tenth gesture | 114–117 ms | 20–27 ms |
| Gesture after consolidation | 38–58 ms | 3.5–5.0 ms |
| Undo / Redo, button and keyboard | 39–41 ms | 3.9–4.9 ms |
| Following CSG cut | 22–24 ms | 22–24 ms |

- The final 30-warp Clay Sphere run kept the non-consolidating gestures at 38–63 ms; the tenth, twentieth and thirtieth releases took 114, 134 and 117 ms. Per-gesture work did not accumulate across the three consolidations. The wall-clock maximum between frame starts was 18–35 ms in all runs.
- `edit-enqueue` (compose, freeze, queue) measured 0–0.1 ms for ordinary previews and 6.5–6.8 ms for a consolidation commit. `publishMs` was 0.4–0.9 ms and publish-to-submit 0.1–0.3 ms. Admission-to-publish dominated at 53–59 ms on Clay Sphere and 3.3–4.2 ms on Terracotta Portrait. Per-frame stream planning and bake submissions were only 1–3 ms, and only the initial copper edit used the edit worker. Follow-up continuous-drag testing below showed that most of that wait was the shared camera streaming cell budget, not composition or upload.
- Review of the uncommitted diff found and fixed three integration gaps: a queued undo/redo could be applied after a new press started a stroke; nested fields below a transform or opaque operator were invisible to `has_deformation`; and a stale deformation snapshot was rejected without telling undo/redo. The viewer now queues history before pointer input, blocks new presses while history waits, `Node::has_deformation` recurses, and `set_deformation` returns whether it applied. The smoke covers keyboard history; the 39-warp picker stress test remains green.
- Native verification: `cargo test -p sdf-core -p sdf-gpu --all-targets` passed (113 sdf-core unit tests, 16 `clipmap_stream_edits` including the new moved-cell case, 5 sculpt deformation integration tests, and the GPU material suite including moved-material parity). `cargo check --workspace --all-targets`, `cargo fmt --all -- --check` and `cargo clippy -p sdf-core -p sdf-gpu -p sdf-web --all-targets` were clean. `./scripts/build_web.sh` built the release bundle, and `scripts/web_smoke.mjs --sculpt-deform` was run against that bundle.
- After the continuous-drag follow-up: `cargo test -p sdf-gpu --lib` (19 passed, 1 ignored, including the new `edit_budget_tests`), `--test materials` (7), `clipmap_edits` (14, serially), and `sdf-core`'s `sculpt_deformation` and `clipmap_stream_edits` (5 + 16) passed. The release bundle was rebuilt and the final smoke passed on both scenes; `cargo fmt --check` and clippy were clean.
- After the cursor-pick follow-up: `cargo test -p sdf-core --lib` (114 passed, including `explicit_consolidation_removes_recent_maps`), core deformation and stream integration suites (6 + 16), `sdf-gpu --lib` (19 passed, 1 ignored), and GPU materials (7) passed. `cargo check --workspace --all-targets`, `cargo fmt --check` and clippy were clean. The final release bundle passed the hover test (39 strokes, bound 24, cursor-pick median 2 ms, p95 3.5 ms, max 3.6 ms, no long-task entries) and the Clay deformation smoke.
- After the smooth-addition follow-up: `cargo test -p sdf-core --lib` (114 passed), `sculpt_deformation` (6) and `clipmap_stream_edits` (16) passed; `cargo check --workspace --all-targets`, `cargo fmt --check` and clippy were clean. The default `sculpt_addition_bench.mjs` run measured centre medians of 19.1, 41.5 and 237.9 ms for baseline, baseline-serial and deformed (off-centre 19.0, 3.7 and 7.1 ms), with zero long tasks and centre plan frames 4 → 21.5. The native benchmark measured 640 → 3,812 dirty bricks and 3 → 19 plan slices. This follow-up adds benchmarks and diagnosis; planner behavior is unchanged.
- After the sample-bound follow-up: all `sdf-core`, `sdf-gpu`, and remaining workspace package tests passed, including the new stored-sample proof cases, the generation/abort path, the 48-byte metadata layout, CPU-teacher sample-extrema parity, and an asynchronous GPU deformation readback. `cargo check --workspace --all-targets`, `cargo fmt --all -- --check` and clippy for core/GPU/web/app were clean. The final release-Wasm browser run (Chrome 159.0.8154.112) measured centre medians of 20.35, 42.95 and 99.6 ms for baseline, baseline-serial and deformed; off-centre medians were 19.75, 4.75 and 7.2 ms. Deformed centre plan frames fell from 21.5 to 8.5, long tasks stayed at zero, and roughly 11.2–11.3k of 11.3k resident slots had sample bounds loaded before the centre probes. With `perf_edit_ms=8` the deformed centre run measured 39.7 ms in 3 plan frames with zero long tasks. A preceding final run measured 98.1 ms deformed centre, so differences of a few ms are noise at that stage. The final deformation smoke passed. At that point the serial CPU example deliberately exercised the continuous-bound fallback and reported 3,812 dirty bricks; it now seeds CPU sample bounds instead (see the field-worker entry below).
- After adding the stroke-geometry A/B switch: the same-build 18-Grab addition run measured capsule 98.1 ms / 787.5 plan cells median versus sphere 100.4 ms / 697.5, with off-centre 7.45 vs 7.85 ms. At `perf_edit_ms=8`, capsules measured 40.55 ms and spheres 38.7 ms, both in 3 plan frames. Baseline worker clicks measured 19.25 ms capsules versus 20.0 ms spheres. A browser sphere-mode drag, undo and redo passed; the benchmark now asserts the active stroke geometry.
- After wire-carrying field workers and the 512-target offload threshold: repeated field-worker runs measured the 18-Grab centre probe at 25.7–27.3 ms (off-centre 5.6–6.8 ms), with worker plans in the centre group; the worker baseline was 18.75–19.0 ms. Repeated workers-off deformed runs measured 71.6–99.6 ms centre, and the serial modes showed the largest run-to-run noise. The final four-mode run reported 18.75/22.2/25.7/84.2 ms for baseline, baseline-serial, deformed and deformed-serial. Worker-on and workers-off deformed final canvases matched pixel-for-pixel at 1280×720. A fieldless sphere-chain drag used eight worker shards and passed undo/redo. The core suite includes the new field-carrying external-worker/serial schedule parity test and the exact field transport and lattice-fingerprint tests.
- The native `sculpt_addition_bench` now seeds CPU-evaluated sample extrema for the 5,801 deformation-support bricks it evaluates (1.55–1.65 s of benchmark setup, not plan time); its deformed centre probe reports 781 dirty bricks, 5 plan slices and 4.4–4.6 ms plan time, versus the old continuous-fallback 3,812 and 19 slices. Final checks: `cargo test --workspace` passed (118 sdf-core library tests and 18 `clipmap_stream_edits`, with one timing-gated GPU test ignored by its suite), `cargo check --workspace --all-targets` passed, and `cargo fmt --all -- --check` plus clippy for core/GPU and the wasm web crate were clean.
- After coarse-first deformation previews: the dedicated deformation threshold and all-deform Batch path landed with `deformation_batches_publish_coarse_first_when_enabled`. Same-build A/B cut the last accepted 80 cm/100 px Clay revision from 180 to 111 ms and 40 cm/100 px Terracotta from 751 to 304 ms, while fine bakes fell from 17,215 to 8,333 and 11,056 to 6,147. Full convergence can still trail the atomic path because L0 is refilled regionally; see the large-brush section. A converged large-Grab browser image matched its atomic counterpart pixel-for-pixel. The deformation smoke and deformed addition benchmark passed (25.25 ms centre, 11,301.5 sample bounds). Full workspace tests passed (118 sdf-core library tests, 19 `clipmap_stream_edits`, one timing-gated GPU test ignored), and check/fmt/clippy were clean.
- After preview throttling: same-build throttle A/B accepted 2 vs 6 previews for the 80 cm/100 px case, 3 vs 4 for Terracotta, and 9 vs 31 for a 1.5 s large drag, cutting max edit-to-submit from 138 to 36 ms, 466 to 351 ms, and 188 to 38 ms; ordinary 30 cm/40 px stayed at 2 previews and was unchanged. Press-to-last-fine improved from 849 to 826 ms, 1,133 to 963 ms, and 2,663 to 2,250 ms. The converged large-Grab image with the throttle on matched the throttled-off image at every pixel. The deformation smoke and deformed addition benchmark passed (27.75 ms centre / 5.75 ms off-centre, 16 worker plans, 11,166 median sample bounds). Final checks: 118 sdf-core library tests and 19 `clipmap_stream_edits` passed (one timing-gated GPU test ignored), with `cargo check --workspace --all-targets`, fmt and clippy clean.
- After holding L0 until release: `ClipmapStream::set_hold_fine_regions` and the viewer start/finish lifecycle landed; the progressive deformation test now verifies that L0 stays unresolved while held and refills after release. Browser perf showed zero regional publications before release with the hold and 18 after release for the 1.5 s drag, versus 94 before release and 112 at the end without the hold. At the default 400 ms spacing, accepted previews went 3 → 2 (80 cm/100 px), 4 → 3 (Terracotta), and 12 → 6 (long drag); release-to-last-fine went 443 → 398 ms, 505 → 331 ms, and 354 → 437 ms (a repeat 400 ms hold run measured 348 ms). Accepted preview work and deferred L0 were reduced, but final convergence was not consistently faster; the Terracotta case improved clearly. The converged image with the hold on matched the hold-off image at every pixel. The deformation smoke and deformed addition benchmark passed (27.25 ms centre / 7.2 ms off-centre, 15 worker plans, 11,301.5 median centre sample bounds). Final checks: 118 sdf-core library tests and 19 `clipmap_stream_edits` passed (one timing-gated GPU test ignored), with `cargo check --workspace --all-targets`, fmt and clippy clean.

## Continuous-drag latency

2026-12-17 follow-up. In continuous use, Grab/Pinch/Expand previews felt much
slower than the isolated gesture timings because each pointer sample is a full
clipmap revision and deformed revisions cannot use the browser edit worker. The
interactive planner was using the same 512-cell step budget as camera
streaming, so a typical preview (roughly 1,600–4,000 dirty cells at the Clay
Sphere defaults) was spread across four to eight frames. Pointer events
correctly collapsed to the newest target, but the visible revision stayed
several submissions behind; a later small move could schedule the next
preview, which looked like a delayed jump. The final target was queued
automatically, but could wait behind a stale in-flight revision.

`ClipmapRenderer` now gives a pure foreground interactive edit its own
dirty-cell budget (`EDIT_PLAN_CELLS`, default 8192) while keeping the
cooperative edit deadline. Camera work and the between-frame extra step keep
`stream_budget` (512). The viewer exposes `perf_edit_cells` to reproduce the
old pacing or tune the tradeoff.

Measured in release Wasm, headless Chrome 159, 1280×720, with a continuous
20-pointer-move drag at 25 ms intervals on Clay Sphere. The two configurations
were run in the same session against the built bundle:

- `perf_edit_cells=512` (old pacing): median edit-to-submit 142–180 ms, final
  target submitted 224–378 ms after the last move, 12–13 preview revisions
  accepted for 20 moves.
- Default (8192): median edit-to-submit 3–22 ms, final target submitted
  18–97 ms after the last move (one run 171 ms), 20 preview revisions
  accepted. The p95 frame-callback gap stayed about 18 ms in both paths.
  A final matched pair on the rebuilt bundle measured 20 ms final settle and
  3 ms median for the default versus 217.5 ms and 73 ms for
  `perf_edit_cells=512`, with no long frame gap in either run.

GPU presentation backpressure occurred in both paths during continuous
dragging; faster planning does not remove the cost of rebaking each preview's
bricks. A 4 ms sculpt edit slice and a gate that stopped previews while the
presentation queue was busy were both tried and rejected: they increased
backpressure and did not improve the final settle. Heavy authored examples
remain slower: at their larger world scale a 30 cm label is a 2.4 m brush,
previews rebake hundreds of bricks with complex active-edit lists, and their
2 ms edit slice still spreads planning across steps (Terracotta Portrait
final settle was about 0.5 s in this test). `edit_budget_tests` in
`sdf-gpu` covers the new budget policy.

## Cursor-picking latency

2026-12-17 follow-up on the regular Clay Sphere, not an authored example.
With 20 added primitives and 19 Grab strokes, simply moving the pointer without
pressing produced browser long-task entries of 117–120 ms. Each completed
deformation stroke had left its analytic warps in `DeformField::recent`, so the
scene's global Lipschitz bound reached 1,352: the sampled-lattice bound
multiplied by up to nine recent-warp gradient bounds. `Node::trace_deformed`
uses that global bound for every hover ray, and a ray could exhaust the
8,192-step budget. The new `cursor-pick` perf samples reported median 116.5 ms,
p95 453 ms and max 492 ms; 18 of 19 Grab presses landed in that run.

The viewer now commits every deformation release through
`DeformationState::consolidated()`: a drag preview keeps one analytic recent
map, and release folds it into the sampled lattice before the revision is
queued. The ten-map limit still applies inside the core for previews and other
callers. In the rebuilt browser, the same scene had a Lipschitz bound of 24,
cursor-pick median 2 ms, p95 3.3 ms, max 3.5 ms, all 19 Grab strokes landed,
and there were no long-task entries. The `--sculpt-deform` smoke still passes
on both scenes; its latest timings are in Results.

A support-local pointwise Lipschitz check was prototyped and cut the worst
isolated ray from about 491 ms to 39 ms, but it was not safe to use for a whole
step and did not remove the need to consolidate. The committed consolidation
keeps the existing conservative step bound. Consolidating every release folds
recent maps into the sampled lattice each stroke; the strongest test pinch
resampled with up to about 0.9 mm map error at the 0.025 m spacing, below the
~8.9 mm L0 cell at Clay defaults. If sub-cell precision becomes important,
keep a pick-only consolidated snapshot and leave the committed analytic field
unchanged instead.

## Smooth additions after Grab deformation

2026-12-17 follow-up on the regular Clay Sphere. Two reproducible benchmarks
build the same scene: `scripts/sculpt_addition_bench.mjs` drives the browser
UI, and `crates/sdf-core/examples/sculpt_addition_bench.rs` times the serial
core planner directly. Both add 20 smooth primitives, optionally apply 18
alternating 40 px Grabs at 30 cm and 100% Strength, then add 12 cm smooth
spheres. Four probes land away from the deformation and four over it.

Browser result, release Wasm in headless Chrome 159 at 1280×720 (four probes
per group):

| Run | Centre probe median | Off-centre median | Worker plans | Centre plan frames |
| --- | ---: | ---: | ---: | ---: |
| Baseline, workers on | 19.1 ms | 19.0 ms | 12 | — |
| Baseline, workers off | 41.5 ms | 3.7 ms | 0 | 4 |
| After 18 Grabs | 237.9 ms | 7.1 ms | 0 | 21.5 (max 23) |

Long-task entries stayed at zero throughout; the frame callback keeps its 2 ms
edit slice. The slowdown is the addition transaction taking 20+ frames, not a
stalled renderer. Worker loss accounts for the 19.1 → 41.5 ms difference in the
baseline; the much larger remaining cost is the dirty-cell planning and proof
work. Additions away from the field stay fast after the deformation, which
locates the cost. These are the pre-fix measurements; the implemented
sample-bound result is below.

The serial core benchmark gives the same shape and exposes the dirty set:
without Grabs a probe addition dirties 640 bricks and needs 3 plan slices
(1.6 ms plan work, 369 empty cells); after 18 Grabs it dirties 3,812 bricks
and needs 19 slices (20.3 ms plan work, only 9 empty cells). The initial full
plan contains 8,429 candidate bricks without fields, but 13,122 with fields
(21 wrapped operands, support about 1.5×1.1×1.35 m); 5,637 of those candidates
are inside the field support. The extra dirty bricks are almost all occupied
surface bricks, not new local cells.

The cause is the width of the deformation-wrapped intervals used by the append
dominance proof. For example, an L0 brick 0.10 m from the probe has published
range [-0.462, 0.428] after Grabs but its baked sample range is [-0.014,
0.072]. A brick 0.50 m away is even solid in the sampled field (sample range
[-0.098, -0.067]) yet its published high bound is 0.377, so the smooth-union
value proof fails. `Node::interval` asks the field for `source_bounds` over the
brick; for a cell this small the lattice currently falls back to a whole
16³-sample brick's displacement range. `field_bounds` also skips its 27-probe
tightening whenever an active operand is wrapped by a field. The deformation
field's global bound is 26.11 versus 1.00 for the baseline, so active lists
also grow (for probed bricks, 3 → 11 at L0 and 7 → 19 at L1). `base_active_for` deliberately bypasses the
static base cache when `EditList::has_deformation()`, which adds per-brick work.
Worker offload is also disabled for every deformed revision. The combination
marks thousands of old bricks dirty, and the 2 ms edit slice turns that into
20+ frames of latency. The renderer itself is fine.

Tightening `Lattice::source_bounds` by walking the actual lattice-cell corner
samples cut the dirty count from 3,812 to 2,227, but raised plan work from
20 ms to 255 ms because every interval evaluation became much more expensive.
A cached 4³-sample sub-block displacement bound cut it to 2,672 with plan work
around 30 ms; not enough of a win for the memory and complexity. Neither was
kept. Before the sample-bound fix, running the browser benchmark with
`--edit-ms 8` cut the deformed centre median from about 235 ms to 98 ms and
the plan frames from 21 to 6 in a separate run, still with no long tasks; that
traded frame pacing for latency without removing unnecessary rebakes. The
sample-bound proof below addresses the rebake amplification; carrying the
sparse fields to the edit worker was the next structural step and is
implemented below. Both benchmarks are the acceptance gate.

### Implemented sample-bound fix

The GPU bake already reduces each brick to `dmin`/`dmax` when it picks the R8
quantisation scale. Those two f32 values are now written into the brick
metadata (`BrickMeta` grows from 32 to 48 bytes; the clipmap bake keeps its
existing eight storage bindings). `ClipmapStream` keeps a per-slot sample-bound
table and a generation token. Generations advance on allocation, retirement
and abort, so a readback captured for an old slot cannot install bounds into a
new one; meta copies carry the sample extrema with the samples.

`ClipmapRenderer` reads the metadata with a nonblocking copy and maps it on a
later frame, at most 8,192 slots per request. Stale tokens are filtered before
the staging buffer is allocated. The readback runs only for scenes with a
deformation field: when a field first appears, all currently published slots
are seeded (covering the initial static/camera bricks); after that, edit and
camera bakes queue their slots. Scenes without fields pay nothing. Stored
bounds are widened by 1e-4 to cover f32 evaluation/rounding.

At the cell-level dominance proof, union and subtract now use the stored
sample extrema for both the value limit and the surface-free sign shortcut.
Intersections keep the continuous upper-bound comparison, and occupancy,
static-page and block proofs keep the conservative field intervals. Missing
or stale sample bounds fall back to the unchanged continuous path.

Sample-bound benchmark before field-carrying workers (Chrome 159.0.8154.112,
same 20 additions, 18 Grabs and eight probes, no explicit settle):

| Run | Centre median | Off-centre median | Worker plans | Centre plan frames |
| --- | ---: | ---: | ---: | ---: |
| Baseline, workers on | 20.35 ms | 19.75 ms | 12 | 1 |
| Baseline, workers off | 42.95 ms | 4.75 ms | 0 | 4.5 |
| Sample bounds after 18 Grabs | 99.6 ms | 7.2 ms | 0 | 8.5 |

Long tasks stayed at zero. Before the probes, roughly 11.2–11.3k of the
11.3k resident slots had sample bounds loaded. At that stage the deformed
centre addition reported about 16.6 ms of CPU planning, occupancy ~10–11 ms,
active lists 2–4 ms and bounds ~2 ms; a revision containing `Node::Deform`
could not use the edit worker. With `perf_edit_ms=8`, the deformed centre
median was 39.7 ms in 3 plan frames, again with zero long tasks. Those numbers
are the pre-worker reference; the following section supersedes the deformed
worker path.

Tests cover sample sign/value shortcuts, generation gating and abort clearing,
exact metadata layout, sample extrema against the CPU teacher, and the
asynchronous GPU readback after a deformation bake. The browser deformation
smoke passed on the final bundle. The serial core example now seeds exact
per-brick sample extrema on the CPU for bricks intersecting the deformation
support: the 18-Grab centre probe reports 781 dirty bricks, 5 plan slices and
4.4–4.6 ms plan time, versus the old continuous-fallback 3,812 and 19 slices.
The CPU seeding covered 5,801 bricks and took about 1.55–1.65 s of benchmark
setup, reported separately and not counted in plan time; the browser gets the
same extrema from the GPU bake.

### Deformation fields on the worker wire

Workers previously rejected every revision containing `Node::Deform`, so a
proof-seeded addition over a deformation necessarily ran the serial planner.
The request now sends an extra `Uint32Array` beside the Float64 request and
carries the field wrapper mapping for cached base nodes and authored suffix
nodes. Spheres, sphere chains and capsule tubes all keep their authored shape.
Fields are sent as references to cached sparse lattices: the Float64 request
names field IDs, and the u32 payload carries lattice fingerprints, any missing
lattice words, and each field's raw fingerprint plus up to ten recent warps.
A worker that already has a lattice by fingerprint receives only the recent
stack. Field-free requests leave the worker cache untouched; field-bearing
requests replace its referenced lattice set, so memory stays bounded and
previews sharing one lattice do not resend its samples. The main thread still
runs the stored-sample dominance proof and chooses target cells, so the worker
needs the fields rather than the per-slot sample-bound table.

`DeformField` now has `lattice_fingerprint()` and the wire helpers
`encode_lattice_words`, `decode_lattice_words`, `encode_recent_words` and
`with_recent_words`; `EditList::replace_node` is public so the worker can wrap
cached base nodes. Encoding preserves raw fingerprints and exact f32 sample
bits, and rebuilding recomputes gradients, bounds and support. The browser also
keeps the wire header and IDs on every shard, with zero fields for field-free
work.

The 512-direct-target offload threshold keeps small additions on the main
thread; `MIN_CELLS_PER_WORKER = 256` still controls shard granularity. Field
transport is verified by two field tests in core, a native external-worker
versus serial schedule test on a `Deform` stack, and an end-to-end browser
check. The final four-mode run (release Wasm, headless Chrome 159, 1280×720,
20 additions and 18 Grabs) measured:

| Run | Centre median | Off-centre median | Worker plans | Centre plan frames |
| --- | ---: | ---: | ---: | ---: |
| Baseline, workers on | 18.75 ms | 2.65 ms | 12 | 1 |
| Baseline, workers off | 22.2 ms | 3.05 ms | 0 | 3 |
| Deformed, field workers | 25.7 ms | 6.45 ms | 15 | 1.5 |
| Deformed, workers off | 84.2 ms | 6.05 ms | 0 | 7.5 |

Repeated field-worker runs stayed at 25.7–27.3 ms centre; the serial path is
noisier, with repeated baseline-serial centre runs spanning 22.2–42.95 ms and
workers-off deformed runs 71.6–99.6 ms. The conclusion therefore rests on the
stable field-worker runs and the within-run comparison: the 18-Grab centre
addition is now close to the 18.75–19.0 ms worker baseline, and the 99.6 ms
serial gap is mostly closed. With workers
enabled, the benchmark's new `--out-image` option produced worker-on and
worker-off deformed PNGs with zero differing pixels at 1280×720. A sphere-mode
drag against a fieldless base also sent sphere-chain work to eight worker
shards and passed undo/redo. Pure Grab/Pinch revisions still seed geometric
edit boxes rather than target cells and remain serial; that path is listed
under remaining follow-up.

### Large-brush Grab latency, coarse-first previews, preview throttling, and L0 hold

A Grab's inverse map must stay smooth, so `grab_drag` widens the effective brush
radius as the pull grows (up to 2× at `MAX_GRAB_FRACTION = 0.5`); support
volume can grow by up to 8×. A 0.8 m Clay brush measured an effective radius of
about 174 px at a 100 px pull and about 244 px at 140 px. The radius growth is
why dragging farther is disproportionately expensive.

Deformation revisions have no CSG dominance proof. The stream projects the full
support box through every clipmap level and cannot use the edit-worker target
path, which plans proof-seeded cells. A first preview for the 0.8 m Clay brush
queued about 24.5k cells; at a 140 px pull the attempted dirty count was 70,182
against 50,592 free slots and the edit failed. With the progressive threshold
below, the same failure point still needed 61,017 against 57,626 free.

Before throttling, every pointer sample during a drag could also create
another full-support preview revision. On a 60 cm/100 px Clay pull dragged over
1.5 s, the atomic path accepted 30 previews; frame pacing stayed normal while
the stream took about 2.08 s from press to its last fine work. That is the
observed "smooth frames, delayed edit" behaviour.

Coarse-first publication now covers all-deformation revisions. The new
`set_progressive_deformation_min_cells` setting allows all-deform Local and
Batch revisions to publish their coarse levels while leaving L0 unresolved; the
browser sets 4,096 and leaves the existing 32,768 CSG threshold unchanged. The
deformation threshold is independent of the global progressive setting, so
ordinary 25–30 cm pulls, including a 40 px pull, stay atomic. Fine L0 cells are
then refilled by the ordinary region scheduler from the current published
revision.

Same-build A/B before preview throttling (release Wasm, Chrome 159, 1280×720;
8-step 32 ms drags unless noted; atomic = `perf_progressive=0`):

| Case | Last accepted revision, edit-to-submit | Baked bricks (observed) | Press to last fine stream work |
| --- | ---: | ---: | ---: |
| 80 cm/100 px Clay, atomic | 180 ms | 17,215 | 539 ms |
| 80 cm/100 px Clay, coarse-first | 111 ms | 8,333 | 777 ms |
| 40 cm/100 px Terracotta, atomic | 751 ms | 11,056 | 1,129 ms |
| 40 cm/100 px Terracotta, coarse-first | 304 ms | 6,147 | 810 ms |
| 30 cm/40 px Clay, atomic / coarse-first | 5.7 / 6.2 ms | 1,664 / 1,664 | 129 / 116 ms |
| 60 cm/100 px Clay, 1.5 s drag, atomic | 268 ms | — | 2,079 ms |
| 60 cm/100 px Clay, 1.5 s drag, coarse-first | 110 ms | — | 2,325 ms |

The coarse-first path cuts immediate edit latency and fine-level rebake work,
most clearly on the heavier authored example. It defers L0 to the region
scheduler, so full-resolution convergence does not necessarily improve and was
slower on the Clay cases above. A browser probe that waited for convergence
produced pixel-identical final clay images for the progressive and atomic runs,
so the remaining cost is time, not missing detail. A large 80 cm pull can still
exceed the Clay atlas slot headroom (61,017 needed versus 57,626 free after
progressive).

The preview throttle was added before the L0 hold. While a preview revision is
still in flight or its published fine regions are unresolved, pointer samples
only update the target and are not queued. When the renderer is ready, the
latest target is queued; releasing the pointer still queues the final commit.
`perf_deform_preview_throttle=0` restores the previous one-queued-preview
pipeline.

Same-build throttle A/B before the L0 hold (coarse-first on both sides; off =
previous one-queued pipeline, on = throttle default at that stage):

| Case | Accepted revisions (off/on) | Max edit-to-submit (off/on) | Baked bricks (off/on) | Press to last fine work (off/on) |
| --- | ---: | ---: | ---: | ---: |
| 80 cm/100 px Clay | 6 / 2 | 138 / 36 ms | 7,487 / 6,871 | 849 / 826 ms |
| 40 cm/100 px Terracotta | 4 / 3 | 467 / 351 ms | 6,147 / 5,078 | 1,133 / 963 ms |
| 60 cm/100 px Clay, 1.5 s drag | 31 / 9 | 188 / 38 ms | 28,476 / 19,284 | 2,663 / 2,250 ms |
| 30 cm/40 px Clay | 2 / 2 | 22.8 / 21.7 ms | 1,664 / 1,664 | 117 / 132 ms |

The throttle drops stale pointer samples and cuts accepted preview revisions
and fine work on the large cases; ordinary short 30 cm gestures were unchanged.
Full convergence from press still includes the final fine refill and improved
less. The 80 cm/140 px slot-headroom failure remains. The deformation smoke and
deformed addition benchmark passed at that stage (27.75 ms centre / 5.75 ms
off-centre, 16 worker plans, median sample bounds 11,166).

### Holding L0 until release

The viewer now holds the finest regional level unresolved for the duration of
every deformation gesture by default. `ClipmapStream::set_hold_fine_regions` is
set when a Grab/Pinch/Expand starts; while it is true the ordinary region
scheduler and its brush-priority path skip L0, so coarse levels keep updating
but preview holes accumulate. Releasing the pointer queues the final commit,
`finish_sculpt_stroke` clears the hold, and region refill resumes.
`perf_hold_l0_until_release=0` restores per-preview fine refill.

The previous throttle waited for unresolved fine regions, which would stop
previews once L0 was held. While held, the throttle now ignores unresolved L0
and spaces coarse previews by `perf_deform_preview_interval_ms` (default 400
ms); pointer samples in between are dropped. The first preview is immediate,
and `perf_deform_preview_throttle=0` disables the pending check and the
interval.

Browser perf confirms the hold: with it on, `regionPublications` stayed at zero
until release and then rose (18 regional batches after release for the 1.5 s
drag); with it off, refill ran during the drag (94 before release, 112 by the
end).

A/B at 400 ms preview spacing (hold off = previous per-preview fine refill;
hold on = current default; same build, 1280×720):

| Case | Accepted revisions (off/on) | Max edit-to-submit (off/on) | Press to last fine work (off/on) | Release to last fine work (off/on) |
| --- | ---: | ---: | ---: | ---: |
| 80 cm/100 px Clay | 3 / 2 | 94 / 44 ms | 759 / 778 ms | 443 / 398 ms |
| 40 cm/100 px Terracotta | 4 / 3 | 306 / 209 ms | 851 / 648 ms | 505 / 331 ms |
| 60 cm/100 px Clay, 1.5 s drag | 12 / 6 | 19 / 98 ms | 2,286 / 2,414 ms | 354 / 437 ms |

Accepted revision counts were stable. Release tails were not consistently
better with the hold: an earlier 80 cm hold/off pair measured 370 / 358 ms and
a repeat 400 ms long-drag hold run measured 348 ms release-to-fine work. The
Terracotta case clearly improved. Holding L0 does what was requested—no fine
refill while dragging and roughly half the preview targets on the long drag—but
it moves fine work to release rather than reliably shortening final
convergence. The 400 ms spacing is needed to keep the accumulated fine-hole set
small; at 150 ms the 1.5 s drag tail was 470 ms versus 354 ms off. The 80 cm/140
px slot-headroom failure remains.

The deformation smoke and deformed addition benchmark passed with the hold
(27.25 ms centre / 7.2 ms off-centre, 15 worker plans, centre sample bounds
11,301.5). If final convergence is still the priority, the next levers are a
faster post-release regional refill or suppressing previews for the largest
supports; both trade more feedback or frame headroom.

### Sphere versus capsule strokes

`?sculpt_stroke=spheres` (and the addition benchmark's
`--sculpt-stroke spheres`) builds the same stroke centerline from translated
sphere primitives instead of capsules; a click becomes one sphere rather than
a zero-length capsule. The default remains capsules. This is the A/B switch
for the recent stroke-geometry change; it keeps the current single-edit stroke
and does not restore the old per-dab revision queue.

Before field-carrying workers and the 512-target threshold, same-build
18-Grab addition benchmark:

| Stroke geometry | Centre median | Centre plan cells | Off-centre median | At `perf_edit_ms=8` |
| --- | ---: | ---: | ---: | ---: |
| Capsules (default) | 98.1 ms | 787.5 | 7.45 ms | 40.55 ms |
| Spheres | 100.4 ms | 697.5 | 7.85 ms | 38.7 ms |

Sphere clicks reduce the proof's plan cells by about 11% but the median
latency difference is within run noise. With workers on, baseline clicks
measured 19.25 ms capsules vs 20.0 ms spheres. For this click-addition
workload the capsule geometry change is therefore not the source of the
237.9 → ~99 ms slowdown; the stored sample bounds were. With the final
field-carrying workers, single 18-Grab runs measured capsules at 25.7 ms
centre / 6.45 ms off-centre and spheres at 27.3 ms / 7.2 ms; the difference is
again within run noise. Consistent with the lower plan count, a
coincident-endpoint capsule's interval lower bound is one radius looser than
the sphere's because `primitive_interval` uses the general capsule box bound;
special-casing `a == b` to the sphere interval would recover those cells while
keeping the default capsule tube (not done here). A sphere-mode drag, undo and
redo passed in the browser; the sphere switch changes the primitive geometry
but keeps the current single-edit stroke. This A/B is historical: the sculpt
brush now uses per-dab sphere edits as described below, and the switch is gone.

To reproduce:

```bash
cargo run --release -p sdf-core --example sculpt_addition_bench
node scripts/sculpt_addition_bench.mjs --url http://127.0.0.1:8090/ \
  --out /tmp/sculpt-addition.json
node scripts/sculpt_addition_bench.mjs --url http://127.0.0.1:8090/ \
  --modes deformed,deformed-serial --out /tmp/sculpt-addition-field-workers.json \
  --out-image /tmp/sculpt-addition-field-workers.png
node scripts/sculpt_addition_bench.mjs --url http://127.0.0.1:8090/ \
  --modes deformed --edit-ms 8 --out /tmp/sculpt-addition-edit8.json
```

### Per-dab sculpt brushes

The joined-capsule tube was one edit whose `Node::Union` was replaced with a
longer union on every pointer sample. A `Replace` revision sends both the old
and the new node to the dirty-cell proof, and the new union still contains the
old capsules, so bricks along the whole existing stroke failed the "could this
edit matter here?" test and were re-dirtied and re-baked each time. The proof,
tape pruning, worker wire and node cloning all scaled with the capsule count,
which appeared as progressively slower sculpting during a long drag. The world
viewer's brush did not have this problem because each stamp was its own small
sphere edit.

Sculpt Add/Subtract now uses that same stamp path: `paint_sculpt` starts a
sphere dab on press, samples the held cursor at the world brush's 1/30 s timer
and quarter-radius spacing, and raycasts against a surface snapshot captured at
press. All dabs in one drag therefore sit on the surface the drag started on,
instead of climbing the dabs it has already placed; the next press captures a
fresh snapshot from the latest scene. Each dab is a separate `EditSession`
sphere edit; `queue_stamps` records it as its own `SculptStroke::Dab` entry, so
Undo removes one sphere at a time. Grab/Pinch/Expand still collect one undo
entry per gesture and keep their existing preview and L0-hold path. A press that
misses the clay still falls back to orbiting. Hold-still behavior remains one
dab rather than a column. The browser smoke now
drags an 80 px stroke, requires at least two dabs, checks that the dab count
matches the undo-entry count, and verifies that one Undo removes one dab. The
full `--sculpt-deform` smoke and the baseline sculpt addition benchmark passed
against the rebuilt release bundle.

## Live preview cadence

The 2026-12-19 change keeps the committed lattice and the existing coarse
renderer. While L0 is held, each eligible preview now discards all fine
planning work, even if an earlier preview already marked every cell as
unresolved. Admission excludes all skipped cells from the atlas reservation.
The refill counter increases only for newly unresolved cells. A regression
test using Pinch at a fixed location now plans 1,728 cells on every step.
Previously the second step planned 12,376.

Preview scheduling lives on the active gesture. Only its own queued or
in-flight revision gets a 2–8 ms slice. The planner accounts for time already
spent in the callback and reduces the next budget if the callback exceeds
10 ms. While previews are arriving, the timer targets a 60 Hz frame period
with an 8–16 ms wait after each callback. A full GPU queue defers enqueueing
the next preview, preserves the latest target, and increases the delay.
Twelve successful submissions allow a 1 ms reduction. Releasing the pointer
bypasses this gate and returns to the ordinary edit budget and timer.

### Browser measurements

Compare the release Wasm viewer at `1e032c8` with these changes using
[the Grab benchmark](web-viewer.md#measuring-grab-previews). Run headless
Chrome 159.0.8154.112 with WebGPU on macOS arm64 at 1280×720, with
`perf=1&perf_gpu=1`. Each run starts in a fresh tab. The pointer travels a
270° arc over approximately two seconds, with 120 moves at 17 ms intervals.
Pull is a percentage of the projected brush radius. The history case adds
six alternating 10 px Grabs before the measured gesture.

The table reports the median of three runs for each build and gesture.
Each pair shows baseline → updated. Updates count distinct submitted preview
revisions during motion. The gap column measures the 95th percentile of
time between changes within each run. Input delivery ends at the document
capture listener. Neither metric includes scanout.

| Scene | Size slider | Pull | Updates/s | Preview gap p95 (ms) | Input delivery p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clay Sphere | 80 | 45% | 19.6 → 55.8 | 96.5 → 18.3 | 15.8 → 15.6 |
| Terracotta Portrait | 40 | 75% | 13.7 → 53.3 | 153.7 → 21.9 | 15.8 → 15.9 |
| Portrait after six Grabs | 40 | 75% | 10.9 → 51.4 | 156.8 → 23.1 | 15.4 → 16.5 |
| Snow Cone | 30 | 75% | 19.7 → 41.3 | 77.2 → 40.2 | 15.4 → 17.7 |
| Portrait, large pull | 60 | 85% | 9.8 → 27.6 | 135.6 → 45.1 | 16.2 → 19.3 |

Chrome reported no long tasks during motion in any of the 30 runs. The
larger CPU slice had a measurable cost. On the large pull, p95 callback
duration grew from 3.6 to 9.7 ms and p95 gaps between all submitted frames
grew from 20.7 to 27.2 ms, even as the sculpture updated more often. Across
the 15 runs per build, the GPU queue prevented submission on 7 callbacks
before and 19 after. All releases submitted a separate revision with the
ordinary 2 ms foreground edit budget. Fine-level convergence was outside
the timed window.

The Sculpt smoke passed on Clay Sphere and Terracotta Portrait, including
undo/redo, a subsequent cut, orbit and per-dab undo. With profiling off,
the 320×320 center crop of Portrait after the 75% pull matched the baseline
PNG byte for byte. A separate control with `perf_edit_ms=2&perf_tick_ms=16`
confirmed both timing overrides remained fixed through the drag.

## GPU volume preview

Grab uses the GPU volume preview introduced in `49c373b` by default.
Use [the Grab benchmark](web-viewer.md#measuring-grab-previews) with
`sculpt_preview=adaptive` to compare the clipmap path. Both modes commit the same lattice
on release. A captured gesture evaluates the published scene once on press,
then traces the captured field through the current inverse warp. Outside
the warp sphere, rays still traverse the clipmap. A stroke that cannot
capture a stable revision falls back to adaptive previews.

The centre of a Grab stays inside a disk on the press plane. At full
strength its maximum travel is one brush radius and its maximum support
radius is twice that. The capture shader skips scene evaluation at texels
farther from this disk than the maximum support plus three voxels for
normal estimation and filtering. At full strength with an axis-aligned
plane, about 43% of the 96³ texture needs evaluation. Lower strength
reduces the world-space extent at the same resolution. The reusable
RGBA16Float texture costs 6.75 MiB, plus an edit buffer during the gesture.

### Browser comparison

On 2026-12-19, headless Chrome 159.0.8154.112 on macOS ran both modes
in the same release Wasm build at 1280×720 with WebGPU and
`perf=1&perf_gpu=1`. Each row uses the same slider, arc and history as
the earlier [cadence test](#live-preview-cadence). Each pair shows
adaptive → volume, using medians of three runs per mode. The last column
ends at the first submission of the committed revision, before fine refill
necessarily completes.

| Scene | Distinct updates/s | Gap p95 (ms) | Input delivery p95 (ms) | Release to commit (ms) |
| --- | ---: | ---: | ---: | ---: |
| Clay Sphere | 56.7 → 57.2 | 18.6 → 18.5 | 15.1 → 14.8 | 79.7 → 29.8 |
| Terracotta Portrait | 55.8 → 57.2 | 18.7 → 18.2 | 16.3 → 15.1 | 120.0 → 87.4 |
| Portrait after six Grabs | 49.8 → 56.8 | 22.9 → 18.5 | 16.7 → 15.0 | 122.6 → 88.8 |
| Snow Cone | 42.4 → 48.4 | 39.6 → 35.2 | 15.9 → 14.9 | 62.6 → 73.9 |
| Portrait, large pull | 27.7 → 56.4 | 45.5 → 18.5 | 17.5 → 14.8 | 409.1 → 145.4 |

The large pull benefited most. Its p95 frame callback fell from 9.7 to
1.0 ms. Snow Cone still had irregular updates and a slower release.
No browser long tasks occurred during the 30 measured drags. All 15 volume
runs captured once, queued zero live revisions and submitted one commit.
Every intervening frame kept the final warp until the committed revision
first appeared.

### First movement

The usual 100 ms pause after press can hide capture work. A separate
`--press-ms 0 --gpu-done --moves 40` test started moving about 18 ms
after press. Times below run from the first input timestamp through the
WebGPU queue completion callback for the first changed frame. They include
callback scheduling and exclude display latency. Each result is a median
of three runs. Full capture used the viewer at `35dea05`.

| Scene | Adaptive (ms) | Full capture (ms) | Skip unreachable voxels (ms) |
| --- | ---: | ---: | ---: |
| Portrait, large pull | 63.4 | 37.8 | 25.1 |
| Snow Cone | 51.0 | 68.5 | 46.7 |

### Surface and history checks

With profiling off, 480×480 crops of Clay, Portrait, the large Portrait
pull and Snow Cone returned exactly to their starting pixels when the
pointer moved back to the press point. Final crops matched the adaptive
path byte for byte. Across two held positions per case, skipping unreachable
voxels changed at most 16 pixels per crop by one 8-bit channel value.

The preview still approximates the committed surface. On the large Portrait
pull, 438 pixels changed by more than 32 in any RGB channel between the
held preview and the settled image, compared with 536 for adaptive.
An outward pull starting 150 px right of centre moved the cheek silhouette
and gold earring together. The same comparison counted 61 pixels for
volume and 99 for adaptive. The final crops again matched.

Both modes passed the Clay and Portrait smoke tests, including twelve
Grabs, undo/redo and a subsequent cut. A 390×844 Chrome touch emulation
run also exercised the mobile Grab control and submitted one commit.
This only checks interaction on the desktop GPU.

The previous 80 cm Clay slot failures did not recur in single runs at
89% and 114% travel (about 140 and 180 px). Both modes committed both
pulls without changing atlas capacity. The volume path delivered 56.8
and 56.6 updates/s, versus 28.6 and 23.2 for adaptive.

## Remaining follow-up

- **Preview cost and convergence.** Measure capture latency, memory and the transition to the committed surface on mobile GPUs and in longer sessions. Dense capture still evaluates the scene at many points on press. The benchmark excludes post-release fine refill.
- **Box-seeded deformation revisions.** Field transport closes the worker gap for proof-seeded local edits, but a revision that changes a deformation map still seeds geometric edit boxes rather than target cells. Those revisions remain on the serial path. Extending the worker request to accept box work (or turning a bounded subset into target cells) would let live Grab/Pinch previews and releases use the pool too; keep the current serial fallback and verify field identity and recent-map parity.
- **Worker field latency and offload threshold.** The field-worker centre probe now measures 25.7–27.3 ms versus 18.75–19.0 ms with the undeformed worker baseline; the remaining difference is the larger field-affected target and active-list work, not the serial planner. The 512-target offload threshold keeps small additions on the main thread (off-centre 5.6–6.8 ms); re-evaluate it and `perf_edit_ms` if click latency below or above the threshold regresses. Profile `edit-worker-submit` `fieldBytes`/`fields`/`lattices` before changing the wire again.
- **Long-session memory.** The browser runs cover 30 gestures, history sharing and undo. They do not measure browser heap, Wasm memory or GPU buffer growth over hundreds of gestures. A sparse brick holds 49,152 bytes of samples, and undo snapshots retain old allocations; edit workers also retain their referenced lattice set and Wasm heaps. A long-session probe should record all of those together with published upload bytes before setting a memory budget.
- **GPU composition.** Not justified by these measurements: CPU composition/freeze was 0.1–6.8 ms and publishing was sub-millisecond, while admission was 3–59 ms. If composition later becomes visible, a GPU writer must keep byte-for-byte CPU parity, the conservative bounds, the ten-map preview limit and undo snapshot sharing.
- **Precision and worker caching.** No precision failure appeared. Warp constructors still reject supports outside the exact GPU lattice range. The core's static-base/active-list caches and any immutable-base dominance cache still treat a revision containing `Node::Deform` as ineligible; the edit worker now receives operand-root fields instead of rejecting them, and its lattice cache is keyed by content fingerprint with exact raw fingerprints and recent maps. Nested fields under a transform are still detected for those gates but remain unsupported by the clipmap tape compiler, which rejects them explicitly. Per-stroke consolidation resamples recent maps into the lattice; the strong-pinch test showed up to about 0.9 mm displacement error at the 0.025 m spacing, below the ~8.9 mm L0 cell. If that precision matters later, keep a pick-only consolidated snapshot and leave the committed field analytic.
- **Picker headroom after consolidation.** The recent-map multiplier is now removed on commit, but `trace_deformed` still uses the committed lattice's global bound for every ray. In the reproduction it was 24, and cursor picks took at most 3.5 ms. The unconsolidated 39-warp regression still has a bound of about 455 and reaches every sampled hit in at most 1,090 steps. If future lattices push the bound much higher, use a local interval-guided root search or an asynchronous GPU-depth hover pick rather than silently raising the 8,192-step cap, and check the new `cursor-pick` samples against the browser long-task timeline.
