# Performance log — `perf/scale-and-throughput`

Current product performance priorities are browser sculpting workloads. See the [sculpting roadmap](PLAN.md#current-product-direction-browser-sculpting) and [browser benchmark notes](docs/web-viewer.md#measuring-grab-previews). This log preserves the renderer's historical measurements and experiments.

Working notes for the performance pass on the brickmap renderer and the tape
interpreter. Measurements are 1280×720 on the reference Apple M4 Pro (Metal).
Baselines are checked in under `harness/perf/`.

## Method (learned the hard way)

The first experiment in this pass produced a **false 2.3× regression**: an
interleaved A/B turned out to be two runs of the same code with the machine in a
different state (46 ms vs 21 ms for the same binary, minutes apart). Since then:

- Build both variants as **separate binaries**, run them **interleaved**, and
  compare **min-of-N**. A single before/after pair is not evidence.
- Treat <10% as noise unless the interleaved pairs agree.
- `harness/perf/brickmap_measure` now takes a scene list so a single run can
  cover golden and bench scenes, and writes a JSON baseline.

## What landed

### 1. Packed GPU tape instructions (20 B → 8 B)

The GPU instruction stream was uploaded as the host struct
(`op, dst, a, b, imm` as five `u32`s = 20 B). It is now two words per
instruction (`op | dst<<8 | a<<16 | b<<24`, `imm`) decoded with bit operations in
all three shader interpreters (teacher, brick bake, brick trace).

Host keeps the readable struct; only the GPU path packs.

| scene | 20 B | 8 B | tape memory |
|---|---:|---:|---:|
| csg | 39.4 ms | 35.4 ms | 0.2 MB |
| thousand_spheres | 167.0 ms | 165.9 ms | 72.7 → **31.2 MB** |
| menger2 bake | 26.2 ms | 26.4 ms | 7.2 → **3.7 MB** |

Neutral-to-5% faster in the same-session A/B, **2.3× less tape memory**. The
memory result is the point: the per-brick tape corpus is the thing that stops
scenes above ~1k primitives (see "Walls" below).

### 2. Coarser coverage-scan bracket

`march_brick` runs an exact-tape scan when a surface brick's grid samples are all
one sign (the crack safety net). It was sampling the bracket at `h/2`; it now
samples at `h`, halving that scan's evaluations. The near-hit fallback is
untouched, so the strictest quality paths are unchanged.

| scene | before | after |
|---|---:|---:|
| csg | 54.2 ms | 44.6 ms |
| menger2 | 131.4 ms | 121.8 ms |
| orb_cluster | 505 ms | 469 ms |
| thousand_spheres | 288.9 ms | 275.6 ms |

24-scene parity (`cargo test -p sdf-gpu --test brickmap`) still passes, including
the PSNR > 45 / IoU > 0.995 gates.

### 3. Benchmark scaffolding

- `sdf_core::ten_thousand_spheres()` (10,648 spheres) and `bench_scenes()`.
- `brickmap_measure [out.json] [scene ...]` — any golden or bench scene.
- `plan_bricks_only()` — plans bricks and pruned nodes without compiling tapes,
  so descent and tape compilation can be timed separately.
- `harness/perf/brickmap_v1.json` — the baseline after this pass.

### 4. Field-only lossy brickmap mode

`BrickmapRenderMode::Lossy` follows the Turitzin video: the trilinear R8 field is
the surface, with no exact-tape bracket, bisection, coverage scan or tape normal.
Hit placement is a linear epsilon crossing between field samples; normals are the
analytic gradient of the same trilinear interpolant; a bounded field-only scan
closes grazing/brick-boundary silhouettes.

Measured 1280×720 on the reference M4 Pro, same-session A/B with the mode order
reversed in a second round (p50 of three renders per round; the table is the first
round, which is also the committed raw capture):

| scene | exact ms | lossy ms | speedup |
|---|---:|---:|---:|
| csg | 34.9 | 1.4 | ~25× |
| smooth_blob | 26.6 | 1.3 | ~20× |
| smooth_maze | 41.3 | 2.6 | ~16× |
| menger2 | 73.0 | 1.5 | ~49× |
| trefoil_knot | 240.4 | 2.4 | ~100× |
| orb_cluster | 307.4 | 2.6 | ~118× |
| helix_tower | 72.9 | 2.6 | ~28× |
| scaled_rings | 22.8 | 3.9 | ~6× |

Build time is unchanged: the same plan, bake, atlas, tree and tapes are used. The
win is entirely the removed per-hit tape work, so it scales with how expensive the
pruned tapes are. On compact scenes the fixed brick traversal dominates lossy and
the ratio is single-digit. Raw captures:
[`harness/perf/brickmap_modes_exact_v0.json`](harness/perf/brickmap_modes_exact_v0.json)
and [`harness/perf/brickmap_modes_lossy_v0.json`](harness/perf/brickmap_modes_lossy_v0.json).

The counters make the mechanism checkable: lossy reports **0 bracket scans/ray and
0 near-hit scans/ray**, while exact mode runs ~0.03–0.09 brackets/ray and
~0.02–0.05 near-hit scans/ray on this set; the fourth counter becomes the
field-only coverage scan. The quality cost at 160×120 vs exact is PSNR 47–56 dB,
IoU 0.9989–1.0000 and normal p95 2.2–4.7° on `thin_shell`, `smooth_maze` and
`scaled_rings` (see `gpu_brickmap_lossy_mode_tracks_exact_geometry`).

Reproduce:

```bash
SDF_BRICKMAP_MODE=exact cargo run -p sdf-gpu --example brickmap_measure --release -- \
  /tmp/exact.json csg smooth_blob smooth_maze menger2 trefoil_knot orb_cluster helix_tower scaled_rings
SDF_BRICKMAP_MODE=lossy cargo run -p sdf-gpu --example brickmap_measure --release -- \
  /tmp/lossy.json csg smooth_blob smooth_maze menger2 trefoil_knot orb_cluster helix_tower scaled_rings
```

### 5. Multi-level clipmap (Phase 6)

The clipmap is a new renderer, not a mode of the single-cascade brickmap, so its
numbers are a separate baseline: [`harness/perf/clipmap_seed0.json`](harness/perf/clipmap_seed0.json).
Nine levels, 16 m base extent, ring ownership, one 512³ R8 atlas, active-edit
bake, full rebuild per pose, 1920×1080 lossy on the reference M4 Pro:

| pose | bricks | plan | bake | render p50 | atlas | bricks/ray |
|---|---:|---:|---:|---:|---:|---:|
| `hero_eye` | 98,519 | 1.05 s | 1.69 s | 31.2 ms | 37.6 % | 7.01 |
| `hero_air` | 69,368 | 0.86 s | 1.53 s | 27.6 ms | 26.5 % | 4.28 |
| `mid_air` | 29,282 | 0.62 s | 0.72 s | 32.9 ms | 11.2 % | 3.67 |
| `far_eye` | 66,759 | 0.58 s | 0.77 s | 33.0 ms | 25.5 % | 6.78 |
| `edge_out` | 59,532 | 0.55 s | 0.81 s | 26.6 ms | 22.7 % | 2.54 |
| `cave` | 99,144 | 1.01 s | 1.77 s | 6.4 ms | 37.8 % | 1.61 |

What the numbers say:

- **Ring ownership is worth taking.** Full nested plans 88,133 bricks at
  `hero_air` (33.6 % of the atlas); ring plans 69,368 (26.5 %) and renders the
  same surface at IoU > 0.99. Ring is the default; full nested is kept for A/B.
- **The atlas is not the wall.** The worst measured pose uses 38 % of a 512³
  atlas with no eviction, which confirms the `docs/large-world-scene.md` §6
  estimate. Capacity failures are a loud `AtlasCapacity`, never a dropped brick.
- **The boundary fix costs 0.1 % more bricks.** Requiring a brick within 1e-3
  voxels of a surface keeps the solid-side brick when a face lands on a brick
  boundary (`docs/clipmap.md` §5). The 16 m base adds one near level: `hero_eye`
  is 98,519 bricks (37.6 %) instead of 92,149 at 32 m/eight levels, for a 2×
  finer near field.
- **The 16 m base halves the near-field cell size.** Level 0 is 3.6 cm cells /
  25 cm bricks; the renderer still fits the frame (1080p p50 6–33 ms) and the
  viewer's 720p average improved from ~17 ms to ~11 ms in the capture because
  the finer level is cheaper per brick than the level-1 shell it replaced.
- **The 1080p target is Phase 9's.** 6–33 ms p50 is the Phase 6 result; 60 fps is
  not claimed here. p95 is three samples per pose and noisier than the p50.
- **Bake is the larger half of the build** at the hero pose (1.7 s versus 1.0 s
  of planning), which is the expected consequence of rebuilding all nine levels
  from a full edit corpus. Phase 7 removes the full rebuild; Phase 9 profiles the
  bake.

Reproduce:

```bash
cargo run --release -p sdf-gpu --example clipmap_measure -- \
  harness/perf/clipmap_seed0.json
cargo test -p sdf-gpu --test clipmap
```

### 6. Camera-following streaming (Phase 7)

The 1200-frame committed flythrough (`clipmap_flythrough`, 20 s path,
1920×1080, edge budget 4096) measures **render p50 11.4 ms / p95 16.5 ms** and
**frame p50 11.4 ms / p95 16.5 ms / p99 38.3 ms**. That is the Phase 6 render
cost plus 7 recenters and 6,776 edge bricks; streaming does not make the common
frame more expensive. The p99 is planning, not rendering.

The path averages ~1 m/frame. The entering band for a 1 m shift is far above
the 60k cap, so most frames intentionally keep the published stack and four
updates fit where the path slows. A slowed 4800-frame run (320×180) exercises
the update path continuously: **167 recenters, 58,393 edge bricks baked, 78,182
retired**, frame p50 1.5 ms / p95 20.0 ms. The streaming CPU (recenter + batch
plan + bake submission) is 7.2 s over 4800 frames in that run, i.e. 1.5 ms per
frame amortized; the p95 is the cold `CellPlanner` descent on a new window.

Two edits make the update cheap enough to budget:

- **Stable slots.** A brick keeps its atlas slot across a recenter; the atlas
  address is the slot, so the trace shader did not change. Leaving slots go
  through the existing retire list, and only the entering band is copied into
  the atlas (one 8³ buffer-to-texture copy per brick).
- **Batch occupancy descent.** `CellPlanner` plans a batch through one shared
  octree descent instead of one path per brick. A per-brick path re-prunes every
  ancestor; the first version spent 235 ms on 1024 edge cells, the batch version
  spends a few ms and uses the published map to hide the rest.

The fast-flight cap is the deliberate trade: above it the published fine levels
stay stale and the coarse levels cover the view. The far-camera GPU test
(camera ~1.3 km from the built focus, no updates) still gets IoU ≥ 0.97 against
the teacher with no region-sized holes.

### 7. Streaming update pass (2026-11-17)

The update path was the wall: a 0.25 m recenter cost ~44 ms of planning and
~17 ms of GPU because it re-interned the scene on every domain change, planned
the entering band cell by cell, tracked a dense 64³ window in `BTreeMap`/
`BTreeSet`, and copied the whole 128 MiB atlas. The pass (review:
[`docs/clipmap-performance-review.md`](docs/clipmap-performance-review.md)):

- `CellPlanner::reseat` keeps the interned arena and a **world-keyed** prune
  cache across recenters (no 4.2 ms/level re-intern).
- `CellPlanner::occupied_in_box` plans an entering slab with a hierarchical box
  descent; `plan_pending` splits boxes to the budget instead of sorting cells.
- The stream window is one dense `Vec<u32>` per level; a recenter is a strided
  copy, and ring ownership changes are disjoint boxes. No B-tree keys, no
  262 k-cell scans.
- The atlas is updated with one 8³ copy per dirty brick; the full-atlas blit is
  gone (and `build` no longer performs the same full copy twice).
- `ClipmapPlan::plan` shares one interned planner across levels, skips the
  discarded `BrickTree`/dedup work, and early-outs levels outside the scene
  bounds.
- The tracer has a 4³ occupancy summary (empty blocks are skipped on coarse
  levels) and fetches the hit value and normal from one 2×2×2 corner set.

Measured on mains, Apple M4 Pro:

| Measurement | Before | After |
|---|---:|---:|
| 0.25 m recenter: plan / GPU | 43.7–51 / 16.9–18.7 ms | **11.2–14.7 / 5.7–6.3 ms** |
| 0.25 m recenter: total | ~60–69 ms | **~18–21 ms** |
| 20 m streamed audit wall | 10.28 s | 7.45 s |
| 8 m/s sim, budget 8192: drift / pending | didn't fit 20 ms | **0.5 m / 6,112** |
| Cold plan / build, hero_eye | 1,046 / 1,554 ms | 943 / 1,395 ms |
| 720p hero_eye render p50 | 11.4 ms | **9.0 ms** |
| 1080p flythrough render p50 | 11.4 ms | **10.2 ms** |
| 1080p flythrough frame p50 / p95 / p99 | 11.4 / 16.5 / 38.3 ms | 10.3 / **24.2** / 32.4 ms |
| 1080p flythrough recenters / edge baked | 7 / 6,776 | **29 / 45,887** |

The p95 rise is not a slower common frame: the old stream skipped most of the
fast path, the new one actually follows it (4× the recenters, 7× the edge
bricks). p99 improved and the common frame is faster. Remaining walls: the cold
bake (1.4 s) is still the 512-sample active-list kernel, and the coarse-level
cold plan (L5–L8) is still most of the 943 ms plan.

Raw captures: [`clipmap_flythrough_v2.json`](harness/perf/clipmap_flythrough_v2.json)
and [`clipmap_seed0_v2.json`](harness/perf/clipmap_seed0_v2.json) (hero_eye,
1280×720).

**Reverted:** a direct-write packed `r32uint` atlas (four R8 samples per word).
All GPU gates passed, but the trace paid 32-bit loads for 8-bit samples and the
render regression was larger than the update-copy saving. The 128 MiB staging
buffer stays; a compact per-batch staging area is the lower-risk follow-up.

### 8. Ordered edit streaming (Phase 8)

Phase 8 adds a revision-bound transaction: an edit and a recenter share one
atomic publication, retained bricks copy on write, and the GPU bake corpus is
repacked only for the edits that changed. The workload is
[`clipmap_edit_stress`](crates/sdf-gpu/examples/clipmap_edit_stress.rs): a fixed
add / cut / move / resize / remove sequence every 6 frames, anchored on a
surface at a thin-feature region, with the 2 km world at default selective detail
(79,025 fine slots) and a 512³ atlas. Commands are frozen one per revision and
the camera drifts slowly, so the numbers include combined camera/edit work
without a fast-flight skip storm.

**Apple M4 Pro (Metal), release, 512³ atlas, budget 2048 level bricks/frame.**

| Run | frame p50 | frame p95 | frame p99 | render p50 | edit p50 | edit p95 | publications | peak memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1280×720 camera-only control, 240 frames | 9.12 | 9.16 | 10.73 | 9.12 | — | — | 0 | 302 MiB |
| **1280×720 with edits, 240 frames** | **9.16** | 34.85 | 37.25 | 9.15 | **24.4** | **28.1** | 40 / 40 | 302 MiB |
| 1920×1080 camera-only control, 120 frames | 18.17 | 18.25 | 21.41 | 18.17 | — | — | 0 | 302 MiB |
| 1920×1080 with edits, 120 frames | 18.21 | 43.42 | 46.77 | 18.20 | 24.7 | 28.5 | 20 / 20 | 302 MiB |
| 1280×720 ~10k-edit stress, 120 frames | 7.64 | 45.58 | 53.48 | 7.64 | 36.2 | 44.8 | 20 / 20 | 308 MiB |

The common frame is unchanged by editing (720p p50 9.12 → 9.16 ms). The p95
spike is the edit frame: the transaction plans and bakes its dirty bricks in one
step, and the cold `CellPlanner` lowering of the 1.5k-edit scene costs ~20 ms.
The atlas peaks at 179,806 / 262,144 slots (68.4%) and persistent memory peaks
at 308 MiB, inside the 1.5 GB Phase 8 ceiling.

**Edit-to-visible latency** (issue → the frame that publishes the revision) is
**p50 24.4 / p95 28.1 / p99 29.3 ms** at 720p, **p50 24.7 / p95 28.5 / p99
30.6 ms** at 1080p, and **p50 36.2 / p95 44.8 / p99 45.9 ms** on the 10k-edit
scene, all under the 100 ms hypothesis. All commands published, with zero queued
or pending work at the end and zero rejections; the example asserts the
published pointer grids reference live slots exactly once.

What made it fit:

- **One ordered revision per transaction.** The session coalesces a dragged
  handle to one old/final box and freezes one command per revision; a command
  that arrives during a frozen batch waits for the next transaction. Earlier
  versions composed queued revisions, which turned a mixed add/replace/remove
  batch conservative and invalidated the whole stack (74 k–2.1 M cells).
- **Copy-on-write with the proof.** The changed edit's old/new boxes are
  projected with the prune margin into the target window; an interval-dominance
  proof over 4³ blocks marks retained bricks whose stored R8 values can change.
  The seed is small (a surface brush dirties ~130–400 bricks); a change outside
  the box (an edit that becomes the nearest surface) is caught by the proof.
- **Per-block field bounds.** The proof samples the active fold at the block's
  centre and corners and expands by `L × half diagonal` instead of folding
  loose primitive intervals. Fixing a `Node::Union` interval bug (the fold
  started at `-∞`, so any building subtree reported a `-∞` lower bound) was what
  made the proof decisive for the world.
- **Tape reuse.** The corpus cache keys compiled tapes by structural node hash;
  a 1,504-edit base recompiles **one** tape per appended edit (measured: 1,504 →
  1,505 cache compiles on the first revision) instead of all 1.5k.
- **A shared pool and atomic publish.** Clipmap levels and fine patches allocate
  from one `SlotAllocator`; the fine slots are the dense prefix after the initial
  clipmap slots. Level pointer grids, occupancy summaries, and fine-patch map
  deltas are queued before the next trace, and an aborted transaction retires
  its unpublished slots without touching the published view.

Correctness gates added with the measurement:

- `crates/sdf-core/tests/clipmap_stream_edits.rs` — fresh-plan occupancy after
  add/cut/move/undo, the outside-AABB retained-brick fixture, empty↔occupied
  flips, acknowledgement gating, abort keeping the old grid, and an undersized
  atlas refusing the edit.
- `crates/sdf-core/tests/detail_runtime.rs` — alias resolution across overlapping
  patches, one bake per fine cell, EMPTY entries kept authoritative, conservative
  invalidation, and the shared slot prefix.
- `crates/sdf-gpu/tests/clipmap_edits.rs` — add and undo against a fresh build at
  the same pose, all 512 samples of every dirty brick against the CPU oracle and
  adjacent duplicate faces, a pending edit leaving the previous image untouched,
  a middle delete repacking the corpus, a fine-patch cut publishing maps and
  levels together, and a refused edit keeping the published frame.

Limitations / next steps:

- A non-trailing change (removing an earlier handle), a smooth/intersect edit, or
  a queue overflow falls back to conservative whole-stack invalidation. It is
  refused with the published view intact when the atlas cannot hold a
  replacement slot for every resident brick; the viewer then rebuilds from the
  composed session scene.
- The ~20–30 ms cold planner lowering per edit revision is the p95 frame spike.
  The plan's next step is to lower the scene off the viewer thread (or extend the
  interned arena for appended edits) so the per-frame update budget is 1–2 ms
  CPU / 3–4 ms GPU. The edit frame is a discrete command, and edit-to-visible
  stays well under 100 ms.
- The dense `ten_thousand_spheres` lattice puts thousands of edits in each
  brick's active list and exceeds the GPU storage-binding limit (>128 MiB for the
  packed reference+tape corpus). Oversized corpora are now rejected with a clear
  error instead of a `wgpu` validation panic; the 10k stress scene above is the
  product representation (the 2 km world at 10× density, 9.7k ordered edits),
  where per-brick lists stay small.

### 9. Continuous animation (Phase 9 baseline, review follow-up)

The Milestone A workload now reports wall-time freshness at render completion,
asserts actual camera progress, and separates serial completion-fenced mode from
paced realtime playback. These captures are **baselines**, not acceptance: one
run each, 90–300 measured frames, no warm-up separation, no three-run protocol.
Every summary is under [`harness/perf/clipmap_animation_*.json`](harness/perf/),
with one JSON object per frame in the matching
`clipmap_animation_trace_*.jsonl` (schema version 2).

**Apple M4 Pro (Metal), release, 512³ atlas, ring coverage, nine levels, default
selective detail, 4096-brick budget, 2 ms requested planning deadline, 256 edit
cells per planning call, 0.5 m focus step, 65 536-brick combine limit,
deterministic replay unless marked realtime.** Frame time excludes the one-time
plan/build. GPU bake time is a host wait, not a timestamp query. “Age” is wall
time from emitting the desired sample to the render completion fence, so it
includes preparation, queuing, baking, and render. An unpublished handle counts
as missing, not as zero age.

| Run | frame p50 | frame p95 | frame p99 | update p50 | age p50 | age p95 | publications | frame share | converged | level moves |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| static_control_1280x720 | 10.72 | 10.96 | 11.60 | 0.00 | 0.00 | 0.00 | 0 | 0.0% | yes | 0 |
| camera_only_1280x720 | 18.07 | 26.80 | 33.80 | 4.06 | 0.00 | 0.00 | 55 | 18.3% | yes | 159 |
| trailing_union_1280x720 | 20.77 | 35.24 | 36.19 | 10.04 | 91.92 | 166.86 | 108 | 36.0% | yes | 0 |
| trailing_subtract_1280x720 | 20.92 | 33.55 | 34.72 | 10.25 | 77.75 | 143.12 | 118 | 39.3% | yes | 0 |
| boundary_crossing_1280x720 | 21.74 | 33.02 | 39.76 | 8.62 | 158.63 | 205.13 | 61 | 20.3% | yes | 178 |
| four_movers_1280x720 | 17.43 | 39.74 | 42.86 | 3.84 | 228.35 | 321.11 | 32 | 13.3% | yes | 0 |
| movers_and_camera_1280x720 | 16.58 | 25.61 | 88.18 | 3.55 | 1055.08 | 1372.17 | 6 | 2.5% | yes | 18 |
| movers_and_camera_realtime_1280x720 | 16.79 | 28.76 | 91.61 | 4.03 | 1108.00 | 1439.64 | 7 | 2.9% | yes | 21 |
| fast_flight_1280x720 | 18.15 | 27.73 | 39.47 | 3.88 | 0.00 | 0.00 | 40 | 16.7% | **no** | 122 |
| sixteen_movers_1280x720 | 16.58 | 24.77 | 87.75 | 3.58 | 813.00 | 1044.76 | 6 | 3.3% | yes | 0 |
| overload_1280x720 | 16.00 | 21.37 | 84.51 | 2.98 | 1185.35 | 1556.55 | 1 | 1.1% | yes | 2 |
| movers_then_cut_1280x720 | 14.27 | 15.09 | 19.02 | 3.24 | n/a | n/a | 0 | 0.0% | **no** | 0 |
| static_control_1920x1080 | 19.75 | 19.80 | 19.85 | 0.00 | 0.00 | 0.00 | 0 | 0.0% | yes | 0 |
| trailing_union_1920x1080 | 29.08 | 43.10 | 46.38 | 9.31 | 125.44 | 218.97 | 110 | 36.7% | yes | 0 |
| four_movers_1920x1080 | 26.40 | 50.75 | 52.76 | 3.97 | 361.95 | 486.68 | 22 | 12.2% | yes | 0 |

The controls reproduce the earlier result: rendering alone is 10.7 ms at 720p
and 19.8 ms at 1080p. Bounded planning moves the edited-frame p50 down from the
previous 35–50 ms to 16–21 ms, but it does so by spreading each transaction over
several frames, so freshness regresses: one mover at 720p publishes on 36% of
frames with 92 ms median age; four movers reach 228 ms p50 and 321 ms p95; sixteen
movers and overload sit above 800 ms. The proposed 33 ms freshness gate is not
met outside the camera-only control.

The combined camera + mover workload is now a real combined workload rather than
a camera-starved one: 18 level moves and 131 360 entering cells at 720p, 21
moves in realtime, and `camera_converged` true after drain. The cost is severe:
only six edit publications in 240 measured frames and 1.06 s median age. The
scheduler gives both sides progress, but not both freshness, so the plan's
combined tier still fails.

`fast_flight` is the announced stress failure: 122 level moves but the camera
cannot catch up within the drain cap at a 4096-brick budget and 0.5 m focus
step, so the run exits non-zero after writing its capture. The non-trailing
scenario still publishes nothing: a mover followed by a later subtraction is
conservative, and the 67%-occupied atlas cannot reserve a replacement for every
resident brick. Its capture records 120 rejected targets and no publication.

Incremental preparation is visible in the same summaries. The single-mover run
refitted the index on every revision except the first, built two planners,
re-lowered an existing arena 208 times (208 tapes compiled), and served 24 288
static-base active-list lookups from the world-brick cache against 1 327 scans.
Publication still uploads whole level grids: 157.6 MiB over 108 publications
(about 1.46 MiB each). Memory reporting now separates the 301.5 MiB startup
allocation, the 17.0 MiB revision corpus, and a 1.12 MiB CPU corpus cache with
~1 500 entries.

Fine patches now retain a conservative field interval per baked slot and apply
the same outside-seed dominance proof as the levels; a brute-force CPU test
samples every retained fine cell and finds no changed cell left unbaked.
Cells without a recorded interval, including aliases that were never resident,
are rebound conservatively.

### 10. Fixed-eye capsule edit proof

The coarse and fine invalidation passes now prepare each changed operand's
certified distance bound once. A disjoint box can skip the full operand interval
only when its distance clears the published field's dominance threshold. This
keeps the old and new operand tests, and preserves the interval fallback for
overlaps and operands whose field can grow more slowly than box distance.
Rounded-box intervals also use the exact extrema of the local query box.

An A/B of `capsule_fixed` at 1280×720 used M4 Pro / Metal on battery power,
2 s warm-up and 6 s measured per case, with the default 4,096-cell and 2 ms
planning settings, atlas normals, and selective detail.

| Run | Update CPU p50 / p95 | Fine detail p50 | Frame p95 | New poses/s | Pose age p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 18.38 / 20.02 ms | 7.52 ms | 27.87 ms | 40.7 | 41.35 ms |
| Updated proof | 15.21 / 16.62 ms | 4.96 ms | 23.28 ms | 47.8 | 37.55 ms |

These are single render-completion runs, with a smaller 180-frame
baseline–experiment–baseline check showing a similar CPU improvement for the
distance proof alone. Realtime samples differ as throughput changes. The
16.67 ms frame-work and 33.3 ms pose-age p95 targets still require further
work. New stream traces time the level planning loop separately from level
bake submission.

### 11. Velocity-led camera focus (removed experiment)

The harness and viewer tested shifting the requested clipmap focus in the
direction of travel with a 150 ms horizon. The predictor cleared the old
lead on stops and reversals. Each admitted transaction published as one
coherent update. The implementation and its runtime flags have been removed.

In a 720p Metal probe with 1 s warm-up and 4 s measured, median published L0
reach ahead of the eye sampled 150 ms into the route went from 5.77 to 6.78 m
on the walking control and 5.70 to 6.60 m with the cutter. Cutter age p95 was
213.6 ms centered and 211.1 ms with velocity lead. The share of nominal 60 Hz
slots with a new pose was 17.0% and 16.3%, respectively. These are single
headless runs. Geometric reach measures the grid boundary and leaves
pixel-visible LOD debt unmeasured. The streaming plan now prioritizes
eye-centered coverage and smaller coherent camera updates.

### 12. Static render headroom

The [1080p static profile](docs/clipmap-static-render-profile.md) compares
three world views, multiple internal resolutions, normal sources, and detail
settings. It also provides a benchmark entry point for testing the renderer
without camera streaming or edit work.

### 13. Windowed viewer timing

`SDF_VIEWER_TRACE` writes a CSV with the actual surface and trace dimensions,
update stages, revision and cutter sequence, and the timestamps around GPU
submission and present. Pipelined frames are the default: the current trace and
compositor are submitted in queue order and the next redraw's CPU streaming work
overlaps the previous submission. It waits for the previous submission before
queuing another trace. `SDF_VIEWER_PIPELINED=0` restores the serial loop. The
CSV records this completion observation on the next redraw. The window system's
actual refresh time is still unmeasured.

Three AC autopilot runs on `large_world` (1280×720 tracing, 2560×1600
surface, 8 m/s, 100 measured frames) compared the loops:

| Mode | Period p50 / p95 | Update p50 / p95 | Plan p50 / p95 | Focus lag p95 |
|---|---:|---:|---:|---:|
| serial | 12.78 / 23.49 ms | 1.47 / 7.02 ms | 1.09 / 6.25 ms | 2.53 m |
| **pipelined (default)** | **10.20 / 14.14 ms** | 2.53 / 7.55 ms | 2.17 / 6.89 ms | 2.80 m |

Pipelining cuts the redraw-period p95 by 9.35 ms and the median by 2.58 ms.
Per-update CPU rises because each redraw overlaps more work, but it stays well
inside the frame. Display refresh timing remains unmeasured, so the period is a
redraw proxy, not a display-cadence claim. Raw traces:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

```sh
SDF_ANIM_SCENARIO=capsule_fixed SDF_ANIM_AUTOSTART=1 \
  SDF_STREAM_BUDGET=4096 SDF_STREAM_PLAN_MS=2 SDF_STREAM_STEP=0.5 \
  SDF_VIEWER_TRACE=/tmp/capsule-fixed-viewer.csv SDF_EXIT_AFTER_FRAMES=300 \
  cargo run --offline --release -p sdf-app
```

Pipelining is the default; set `SDF_VIEWER_PIPELINED=0` and use a different
trace path for a matched serial run. Compare the same scene and surface
dimensions and exclude startup and warm-up.

An earlier M4 Pro viewer probe used battery power, 1280×720 tracing, a
2560×1600 surface, and the settings above. It is retained as history, not as
decision evidence; the AC results above supersede it. Timing started 5 s after
the first cutter-bearing submission and covered up to the following 10 s. Each
row is one run.

| Case | Present submissions/s | New poses submitted/s | Pose age at submit p95 | Redraw to submit p95 |
| --- | ---: | ---: | ---: | ---: |
| Fixed eye, serial | 48.3 | 48.0 | 37.2 ms | 22.9 ms |
| Fixed eye, pipelined | 73.2 | 60.0 | 22.0 ms | 17.3 ms |
| Walk, pipelined | 81.8 | 20.4 | 117.3 ms | 21.4 ms |
| Walk, pipelined with 150 ms lead (removed experiment) | 82.0 | 17.5 | 124.6 ms | 22.0 ms |

All four runs completed without stream or surface errors. The fixed-eye
pipeline can submit poses at the source rate in this probe. Redraw to submit
still exceeds 16.67 ms p95, and actual display refreshes remain unmeasured.
Walking still needs independent camera and cutter publication. The
velocity-led run traded cutter cadence for geometric coverage.

### 14. Interleaving walking cuts and camera bakes

`SDF_ANIM_INTERLEAVE=1` in the harness and `SDF_STREAM_INTERLEAVE=1` in the
viewer enable the experiment. A moving trailing hard subtraction can pause
a camera transaction between bake batches if both cutter poses are proven
inert over its staged entering regions. The edit publishes on the current
lattice. The camera continues against the new revision and builds its final
maps from the current published pointers and compatible staged bricks.
Unproven or overlapping work keeps the existing publication order.

On M4 Pro / Metal at 1280×720, a control–experiment–control run and a
follow-up used 3 s warm-up and 8 s measured per case on AC power. Each
run used the 8 m/s walking cutter, atlas normals, selective detail, a
4,096-cell budget, and a 0.5 m focus step. These are headless
render-completion measurements.

| Case | New poses/s | Pose age p95 | Frame work p95 | Peak focus lag |
| --- | ---: | ---: | ---: | ---: |
| Combined control | 10.0 | 215.8 ms | 31.5 ms | 3.40 m |
| Interleaved, eager planner rebinds | 22.5 | 74.3 ms | 28.4 ms | 4.60 m |
| Combined control, repeated | 10.1 | 213.8 ms | 31.7 ms | 3.37 m |
| Interleaved, rebind on use | 26.2 | 67.4 ms | 24.8 ms | 4.60 m |

All runs converged with zero stream failures. The final run recorded
221 camera pauses and 58 rebased camera publications, including warm-up and
drain. Binding only the planners that an edit actually uses during a pause
reduced median CPU update time on edit-admission frames from 18.3 to 12.7 ms.
The scheduler alternates planning turns. It can keep cutter updates moving
while a camera transaction is open, with slower camera catch-up and a frame
cost still above budget.

With the viewer pipeline enabled and focus centered on the eye, the same route
traced at 1280×720 on a 2560×1600 surface. Each row is a single run with
5 s warm-up and 9–10 s measured on AC power.

| Windowed case | New poses submitted/s | Pose age at submit p95 | Redraw to submit p95 | Focus lag p95 |
| --- | ---: | ---: | ---: | ---: |
| Combined control | 18.8 | 122.8 ms | 21.7 ms | 0.97 m |
| Interleaved, rebind on use | 48.7 | 47.8 ms | 18.5 ms | 2.87 m |

Both completed without stream or surface failures. The viewer timestamps
application submissions. Actual refresh cadence and pixel-visible fine
coverage remain unmeasured.

**Production region check (2026-11-22, AC).** The interleaving result above
predates independent region coverage. On the same 8 m/s walking cutter with
the benchmark's `RingRegions(1)` default, three 300-frame runs produced:

| Coverage | Interleave | Cutter advances | Cutter age p95 | Frame p50 / p95 |
|---|---|---:|---:|---:|
| whole rings | off | 6–10 | 1.23–2.73 s | 7.66–8.13 / 14.66–15.91 ms |
| `RingRegions(1)` | off | **99–100** | **91.5–93.7 ms** | 8.64–8.69 / 17.40–18.91 ms |
| `RingRegions(1)` | on | 94–95 | 106–107 ms | 8.64–8.71 / 18.31–19.21 ms |

Regionized camera publication already prevents cutter starvation, and
interleaving now slightly reduces cutter advances and worsens age. Interleaving
stays opt-in; it is not the production default. Data:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

**Teardown fix (2026-11-22).** The final cutter-removal transaction is a
`RevisionScope::Local` edit with roughly 1,400 direct cells planned by the
off-thread edit worker. The drain loop used to spin 4,000 iterations in ~20 ms,
exhausting its cap while the worker was still planning, so removal never
published. The loop now sleeps 1 ms while a removal worker is pending and has a
60 s/60,000-iteration bound.

The loop also gated `ctx.wait()` on actual submissions. A removal worker runs
on the CPU, and waiting on an empty GPU queue could block past the 60 s deadline.

A 300-frame `RingRegions(1)` run on AC now completes in **14.8 s** and a
240-frame whole-ring run in **13.6 s**, both exit 0 and validate the removal.
Removal work and its render remain excluded from the measured interval. The
live viewer stop path uses the redraw loop rather than this tight drain, so its
stop pacing was not re-measured. Raw summaries:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

### 15. Near-first camera publications (default, 2026-11-22)

The near-first recenter publishes L0/L1 and the affected L2 seam before moving
the outer origins; the outer levels catch up on a later camera turn. It had
been opt-in. Three AC runs per mode on `capsule_walk_control` (720p, 300
realtime frames, whole-ring coverage, 6 ms camera lane, latest-camera
scheduler) made it the default:

| Mode | Publications | Rate | Frame p50 / p95 / p99 | Update CPU p95 | Peak pending |
|---|---:|---:|---:|---:|---:|
| whole-stack | 120 (119–123) | 22.3/s | 12.71 / 17.46 / 20.20 ms | 11.75 ms | 21.5k |
| near-first | **166 (164–166)** | **30.6/s** | **11.97 / 15.06 / 17.50 ms** | **9.77 ms** | 26.2k |

The split raises camera-publication throughput by ~38% and lowers the frame and
planning tails; peak pending stays in the same 20–27k range. Under production
region coverage the split is roughly neutral on publication count (191 without,
182 with, at 6 ms) but still lowers the median. It can upload the L2 pointer
grid twice, so `SDF_STREAM_SPLIT_RECENTER=0` and
`SDF_ANIM_SPLIT_RECENTER=0` remain for A/B. Raw summaries:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

`StreamStep.pending_work` was added while validating this change so the
animation benchmark's teardown waits for staged work even when no bricks or
detail jobs are currently countable.

### 16. Coverage-dependent camera planning lane (2026-11-22)

Camera-only planning previously shared the 2 ms edit slice through a fixed
4 ms camera budget. Five AC runs per mode on `capsule_walk_control` (720p, 300
realtime frames, latest-camera scheduler, near-first recenter default) show the
best lane depends on coverage:

| Coverage | Lane | Publications | Frame p50 / p95 / p99 | Peak pending |
|---|---:|---:|---:|---:|
| whole rings | 4 ms | 89 (75–101) | 10.64 / 14.41 / 16.77 ms | 30.2k |
| whole rings | **6 ms** | **166 (164–166)** | 11.97 / 15.06 / 17.50 ms | 26.2k |
| near regions | **4 ms** | **237 (196–266)** | 9.26 / 12.09 / 14.13 ms | 7.5k |
| near regions | 6 ms | 182 (168–200) | 6.54 / 12.93 / 16.47 ms | 7.3k |

Rings need the longer lane to finish a whole-stack transaction. Regions publish
smaller coherent groups and prefer 4 ms, which also lowers p99 and keeps more
publications flowing. The default is therefore 6 ms for `Coverage::Ring` and
4 ms for regionized production coverage; `SDF_STREAM_CAMERA_MS` and
`SDF_ANIM_CAMERA_MS` override it, and `SDF_STREAM_PLAN_MS` still overrides both
lanes. Use 4 ms or less at 1080p, where the static render already exceeds the
60 Hz budget. Raw summaries:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

### 17. Benchmark coverage vs viewer production regions (2026-11-22)

`ClipmapRenderer` in the viewer streams Large World as independent L0 regions
(`RingRegions(1)`), while `clipmap_animation` historically planned whole rings.
The benchmark now defaults to the viewer's `RingRegions(1)` and accepts
`SDF_ANIM_REGION_LEVELS=0` for whole-ring A/B. Three AC runs per mode at a
fixed 6 ms lane with the split off:

| Coverage | Publications | Frame p50 / p95 / p99 | Peak pending |
|---|---:|---:|---:|
| whole rings | 120 (119–123) | 12.71 / 17.46 / 20.20 ms | 21.5k |
| `RingRegions(1)` | **191 (190–199)** | **7.41 / 13.16 / 15.90 ms** | **7.3k** |

Region mode is the product path and cuts the median by 5.3 ms and the backlog
by roughly 3×. It also fixes edit freshness: the same walking cutter advanced
99–100 times at p95 91.5–93.7 ms under regions, against 6–10 times at
1.23–2.73 s under whole rings. It submits more GPU work per frame, so judge
display pacing from the pipelined viewer trace; ring mode stays available for
cross-version A/B.

Regionizing a second near level is not worth it for Large World. Three AC
runs each gave the same 99–100 cutter advances; `RingRegions(2)` lowered age
p95 only from 97.3–98.5 to 96.2–96.9 ms while raising frame p50 from 8.6 to
10.2 ms and using more atlas. Large World stays at `RingRegions(1)`; the
compact fBM world keeps its 2-level setting for its much smaller L0 bricks.
Raw summaries:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

### 18. Generation-stamped publication slot tables (2026-11-22)

`ClipmapStream::publish` previously rebuilt two `BTreeSet`s for every
publication: one for every slot the new grids reference (~100k on a camera
recenter) and one to deduplicate retirements. It now stamps reusable `u32`
generation arrays, so a publication performs no per-slot tree allocation and
retirement clears bounds in place.

| Measurement | Before | After |
|---|---:|---:|
| Ring publish core | 1.6–2.5 ms | **0.5–1.1 ms** |
| Region-mode camera runs | 237 publications, p50 9.26 / p95 12.09 ms | 193–265 publications, p50 7.52–9.02 / p95 11.65–12.08 ms |

The host publish stage is materially cheaper and median CPU is lower; camera
publication count stays within the existing run-to-run spread, so this is not a
throughput claim. The core and GPU retirement/recenter suites pass. Raw
summaries: [`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

### Camera-lane and recenter-step retune after the 0.1 bias (2026-11-22)

With the 0.1 focus bias in place, the region camera lane was swept again:

| Lane | Camera publications | Frame p50 / p95 | Update CPU p95 |
|---:|---:|---:|---:|
| 1 ms | 228–248 | 7.54–7.79 / 9.94–10.76 ms | 5.11–5.87 ms |
| 2 ms | 247–269 | 8.03–8.13 / 10.41–11.13 ms | 5.65–6.21 ms |
| **3 ms** | 261–271 | 8.33–8.77 / 10.89–11.13 ms | 5.90–6.05 ms |
| 4 ms (default) | 253–274 | 8.30–8.69 / 11.33–11.52 ms | 6.49–6.78 ms |

Three milliseconds is a viable alternative (same publications, ~0.3 ms lower
p95), but the cutter age median moved from 97.6 to 98.8 ms and one run reached
101.2 ms, so the 4 ms default was kept. Recenter steps of 0.25/0.5/1.0 m were
also within noise on publications (255–266); the viewer keeps 1.0 m and the
benchmark 0.5 m. Raw summaries:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

### 19. Forward focus bias default (2026-11-22)

A small forward focus bias keeps fine coverage ahead of the eye. Three AC
region-coverage runs per mode:

| Route | Bias | Publications | Frame p50 / p95 | Peak lag |
|---|---|---:|---:|---:|
| straight camera | 0 | 201–219 | 7.58–8.81 / 11.59–11.97 ms | 1.87 m |
| straight camera | **0.1** | **254–262** | 7.99–8.42 / 11.43–11.63 ms | 2.56 m |
| turning camera | 0 | 164–174 | 18.97–20.48 / 23.66–24.62 ms | 3.75–3.92 m |
| turning camera | 0.1 | 163–176 | **18.41–18.97** / 23.04–24.34 ms | 4.11–4.20 m |
| walking cutter | 0 | 99–99 | 8.61–8.67 / 19.07–19.25 ms | — |
| walking cutter | 0.1 | 99–100 | 8.56–8.63 / 18.26–19.15 ms | — |

The 0.1 bias is a clear win for straight camera coverage and neutral for the
cutter and turning route, at the cost of ~0.7 m peak lag on straights. It is the
new default; `SDF_FOCUS_BIAS=0` opts out. Raw summaries:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

### 20. Current default baseline (2026-11-22, AC)

Three 300-frame runs with all current defaults (region coverage, 4 ms camera
lane, 2 ms edit lane, near-first recenter, 0.1 focus bias, pipelined viewer):

| Scenario | Publications | Frame p50 / p95 / p99 | Other |
|---|---:|---:|---|
| camera-only walk | 259 (256–264) | 8.09 / 11.48 / 13.64 ms | 42.8/s, 6.7k peak pending |
| walking cutter | 99–100 | 8.57 / 19.13 / 19.71 ms | 16.4/s, age p95 97–98 ms, transaction p50 42.3 ms |

This is the phase endpoint for the camera-streaming tuning. Raw summaries:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

### 21. One-ahead revision pipeline (2026-11-23)

`RevisionDriver::admit_ahead` now prepares one target ahead of the in-flight
revision, and the benchmark starts that revision's edit worker immediately
after the published frame is submitted, while the GPU wait is still open. This
does not introduce a second stream transaction or GPU work.

Three AC runs per mode on the region walking cutter:

| Mode | Advances | Cutter age p95 | Frame p50 / p95 | Publications |
|---|---:|---:|---:|---:|
| serial (`SDF_ANIM_PIPELINE=0`) | 96–97 | 101–107 ms | 9.4–9.7 / 19.3–19.9 ms | 96–97 |
| **pipeline (default)** | **151–156** | **64.6–65.8 ms** | 10.7–11.2 / 16.2–16.9 ms | 151–156 |

The pipeline trades ~1.5 ms of median frame time for ~55% more cutter
revisions, a ~35 ms lower age p95, and a lower frame tail. The
admission→publication metric rises (55 ms) because admission now happens a
revision ahead; display age is the meaningful comparison here. The live viewer's
`AnimationDemo` now prepares and promotes one target ahead, starts the promoted
worker before rendering, and discards queued ahead work on failure/stop; this is
unit-tested but not headless-measured. Raw summaries:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

### Held-brush one-edit-per-frame diagnostic (2026-11-23)

Short, battery-backed diagnostic, not an AC baseline. 40 frames of
`SDF_EDIT_HELD_BRUSH=1 SDF_EDIT_EVERY=1` on `large_world_2km` at 1280×720 with
detail on exposed queue overflow as the cause of the Conservative rejection:
one overflow dropped 16 revisions and forced a whole-resident transaction
(100,343 replacement slots, 82,670 free).

Queue overflow now applies backpressure instead of dropping revisions. The
backpressure run authored 20 commands, published all 20, had zero failures and
zero Conservative transactions, and retried the full queue on 4 frames. Edit
latency was p50/p95 177/321 ms.

Coalescing the held stroke per publication window was tried and **rejected**:
40 one-per-frame stamps became 20 revisions and 20 publications with no
overflow, and edit latency improved to p50/p95 112/116 ms, but frame p50/p95
rose to **82/98 ms**. That frame-time regression is unacceptable for an
interactive brush, so the benchmark is back to one revision per publication
with backpressure. A later static control also measured render p50 26.6 ms
versus ~11.3 ms earlier, so the host was thermally degraded; absolute frame
numbers from this period are not a clean A/B. The next target is reducing
per-revision planning/bake cost without coalescing, not queue loss. Conservative
invalidation now verifies per-brick reuse, but this diagnostic never reached
that path. Raw:
[`harness/perf/experiments/held_brush_2026-11-23`](harness/perf/experiments/held_brush_2026-11-23).

### Smooth batch scope (2026-11-23)

A single trailing smooth Union/Smooth Difference is Local through the existing
blend-aware dominance proof. An **appended** batch of smooth stamps is also
Batch: `appended_suffix` accepts finite blend operators, and `proof_blocks`
tests each brick with the blend margin. The hard-only homogeneous path still
handles replacements/removals; an operator replacement or a mixed trailing
batch remains Conservative by design.
### Atlas capacity policy (2026-11-23)

The viewer now chooses the atlas side from the adapter's
`max_texture_dimension_3d`, rounded down to a multiple of 8 and capped at the
requested 512. If the resulting atlas cannot hold the requested clipmap plan,
coarse levels are dropped until it fits. Synthetic-limit test: 512 stays 512;
a 300-texel 3D limit selects 296; below 8 returns no valid atlas. This is a
desktop fallback, not a web-specific policy. Raw diagnostics are not needed for
the synthetic limit checks.

### Clipmap edit bake: coincident fixed-fallback copies (nine levels)

Instrumented with GPU timestamps and an edit event log; see
[`docs/clipmap-edit-performance-findings.md`](docs/clipmap-edit-performance-findings.md).
One Add Sphere (r = 0.5 m, y = 7 m) at `SDF_STREAM_REGION_LEVELS=9` re-bakes
847 bricks and 24,832 active edit references: 193 ms of CPU planning, then
110 ms of GPU bake, of which levels 7–9 are 84 % and the fixed fallback alone is
34 ms. The fallback shares the coarsest moving level's world lattice, so those
54 bricks were baked twice with an identical active list. Copying the moving
level's staged samples instead removes 7,400 references and ~34 ms of bake.

Median of three interleaved runs per configuration, 1280×720 on Metal:

| Run | p50 | p95 | worst hitch | stamp → present |
| --- | ---: | ---: | ---: | ---: |
| Isolated edit, before | 13.25 ms | 15.26 ms | 121.3 ms | 292 ms |
| Isolated edit, after | 13.70 ms | 14.60 ms | 88.5 ms | 255 ms |
| Held brush, before | 10.52 ms | 113.63 ms | 118.1 ms | 957 ms median |
| Held brush, after | 10.50 ms | 81.66 ms | 85.2 ms | 783 ms median |

Spread-the-bake scheduling (worker streaming with a per-redraw reference budget)
was measured and rejected: it lowers the tail but raises the median frame above
budget and worsens per-stamp latency. `SDF_EDIT_ALIAS=0` restores the duplicate
bake for A/B.

The planning worker itself was the other half of the latency: 193 ms, of which
the occupancy descent is 73 %. It now runs level-aligned 32-cell tasks on a
shared work queue, one planner and base-active cache per thread, assembling the
schedule by brick position so the result is identical. Median of three runs per
thread count, same binary:

| Threads | Worker ms | Isolated edit latency | Held-brush latency p50 / p95 | Publishes/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 132 | 230 ms | 809 / 1437 ms | 4.6 |
| 4 | 68 | 166 ms | 160 / 166 ms | 15.3 |
| 8 | 55 | 152 ms | 157 / 174 ms | 17.5 |

Redraw pacing is unchanged (held-brush p50 12.0 → 12.9 ms, p95 86.7 → 87.8 ms);
the held-brush route now keeps up with its 10 Hz stamp cadence instead of
queueing. `SDF_EDIT_WORKER_THREADS` selects the count, `0` picks from the
machine (at most eight).

## Phase 8 gate baseline (2026-11-24, AC)

`scripts/phase8_gate.py` now runs the declared Phase 8 gate: walking cutter,
held brush at 10 Hz, held brush at one stamp per frame (stress), and the mixed
command sequence, at 1280×720 on the 2 km world. The first three-run pass on
the gated cases (10 s cutter warm-up, 60 s measured) is in
`harness/perf/experiments/phase8_gate_2026-11-24_ac3/`; the one-run full-suite
pass used for `brush_control` and the 1/frame stress case is in
`..._ac1b/`. The gate definition is in
[`docs/phase8-implementation-plan.md`](docs/phase8-implementation-plan.md).

| Case | Runs | Frame p50 / p95 (ms) | Cutter advances | Cutter age p95 (ms) | Edit p95 (ms) | Publications |
|---|---:|---:|---:|---:|---:|---:|
| cutter control | 3 | 6.78 / 10.92 | — | — | — | 0 |
| walking cutter | 3 | 18.99 / 152.08 | 9.1% of nominal 60 Hz | 227.2 | — | 327 |
| brush control | 1 | 12.19 / 13.64 | — | — | — | 0 |
| held brush 10 Hz | 3 | 12.43 / 62.95 | — | — | 67.8 | 50 / 50 |
| held brush 1/frame | 1 | 57.93 / 66.85 | — | — | 1,340.5 | 150 / 150 |
| mixed commands | 3 | 11.50 / 99.94 | — | — | 107.7 | 50 / 50 |

The cutter's `advance_share` (~38% of produced frames) is not the gate metric;
the nominal 60 Hz proxy is 9.1%. Its publication frames spend about 149 ms in
the render wait with about 700 bricks baked, and the trace does not yet split
GPU bake from trace execution. The brush's edit-active frames spend about 43 ms
in `update_camera` while the camera-only control is 0.0 ms, and its worker is
14 ms total with planner 12.4 ms, occupancy 1.5 ms, active lists 0.06 ms, and
bounds 0.19 ms. On this workload the GPU classifier's occupancy premise is not
the dominant edit cost. These are three-run baselines for the gated cases, but
still only one machine and one power state.

### GPU spans: the publication stall is prefetch camera work

`SDF_GPU_TIMESTAMPS=1` records bake, copy, detail, and trace spans, and the
animation benchmark now splits render time into CPU submit, one-ahead prefetch,
and device wait. An 8 s `capsule_walk` run at 1280×720:

| Component | Measured |
|---|---:|
| GPU bake total / per-frame p50 | 106 ms / 1.05 ms |
| GPU copies total / per-frame p50 | 162 ms / 2.15 ms |
| GPU trace total / per-frame p50 / publication p95 | 54 ms / 0.44 ms / 5.7 ms |
| render CPU p95 | 0.16 ms |
| one-ahead prefetch p95 | 145.1 ms |
| — camera half of prefetch | 145.1 ms |
| — worker-start half | 0.03 ms |
| device wait p95 | 15.2 ms |

The publication-frame stall is inside `prefetch_queued_edit`, but it is not
camera planning: the prefetch calls `update_camera`, which applies the edit
mutation through `apply_revision`. `SDF_STREAM_PHASE_PROFILE=1` measured
`apply_revision` at 144.78 ms p50, of which `proof_blocks` was 143.65 ms; camera
target, edge estimate, mutation, marking, and bounds were below 0.2 ms each.
The GPU classifier does not remove this term. Reproduce with
`python3 scripts/phase8_gate.py --gpu-spans --only cutter`.

The "camera half" is necessary, not redundant. `SDF_PREFETCH_CAMERA=0` skips
it; the cutter gate then measures frame p50 13.18 / p95 170.53 ms, 8.3%
advances, and age p95 389.9 ms, versus 20.72 / 151.21 ms, 9.3%, and 223.9 ms
with it. Skipping pushes the edit application into the next critical path and
regresses p95, cadence, and age. Summaries:
`harness/perf/experiments/phase8_prefetch_camera_2026-11-24/`.

### Proof-block skip: 143.65 → 9.7 ms

`proof_blocks` tested all 64 bricks in every 4³ block of all nine levels. On a
seeded level a block with no recorded published bounds has no resident brick
and is surface-free, so the block can be tested once with
`PublishedBounds::SurfaceFree` instead of running 64 per-cell proofs.
`compute_block_bounds` now marks an unresolved cell's block unknown so the
shortcut cannot skip inherited work.

| Metric | Before | After |
|---|---:|---:|
| `proof_blocks` p50 | 143.65 ms | 9.70 ms |
| Cutter frame p50 / p95 | 18.99 / 152.08 ms | 12.96 / 14.55 ms |
| Cutter advances (nominal 60 Hz) | 9.1% | 44.1% |
| Cutter age p95 | 227.2 ms | 75.8 ms |
| Publications in 60 s | 327 | 1,590 |

The cutter frame budget and convergence now pass here; cadence and age still
miss 98% / 33.3 ms. The next limiter is the revision publication rate, not the
frame budget. Correctness: CPU stream/detail tests and all 12 GPU edit tests
pass, including the fresh-build and quantisation oracles. Summaries and phase
logs: `harness/perf/experiments/phase8_proof_blocks_2026-11-24/`.

### Phase 8 gate passes (2026-11-24)

Three further changes close the gate:

- **Distance-first proof:** `EditProof::leaves_unchanged` checks the certified
  box-distance bound before evaluating the node interval. Far blocks are the
  common case. `proof_blocks` p50 9.70 → **0.93 ms**; `apply_revision` 1.53 ms.
- **One edit worker below 64 tasks:** each extra worker builds a `CellPlanner`
  and lowers the scene (~5 ms/thread). The 550-brick cutter edit is 23 ms with
  eight workers and 11 ms with one. `NativePlatform::run_workers(1)` now calls
  the task inline instead of spawning a scoped thread.
- **Accurate realtime pacing:** the benchmark slept the whole frame gap; macOS
  overshoot left it at ~56 Hz and deflated the nominal 60 Hz advance share. The
  last 1 ms is now a spin wait.

Three-run gate at 1280×720, AC (`harness/perf/experiments/phase8_gate_2026-11-24_final/`):

| Case | Frame p50 / p95 | Cadence | Age p95 | Edit p95 |
|---|---:|---:|---:|---:|
| Cutter control | 10.10 / 15.21 ms | — | — | — |
| Walking cutter | 13.77 / 16.05 ms | **98.5%** of nominal 60 Hz | **29.2 ms** | — |
| Brush control | 10.66 / 10.80 ms | — | — | — |
| Held brush 10 Hz | 10.69 / 18.55 ms | 50/50 published | — | **24.8 ms** |
| Held brush 1/frame | 13.59 / 21.17 ms | 150/150, stress | — | 557 ms |
| Mixed commands | 10.69 / 18.72 ms | 50/50 published | — | **23.8 ms** |

Phase 8 passes without GPU brick classification. The 1/frame brush remains a
stress tier: every stamp publishes in order, but it is far beyond the supported
cadence.

## Combined result (`brickmap_v1.json` vs `brickmap_v0.json`)

| scene | render v0 | render v1 | Δ | tape MB v0 → v1 |
|---|---:|---:|---:|---:|
| csg | 38.1 | 30.5 | −20% | 0.2 → 0.2 |
| smooth_blob | 30.4 | 27.3 | −10% | 0.2 → 0.2 |
| smooth_maze | 39.0 | 36.5 | −6% | 5.9 → 2.4 |
| menger2 | 77.5 | 68.3 | −12% | 7.2 → 3.7 |
| trefoil_knot | 271.6 | 213.6 | −21% | 15.9 → 6.8 |
| orb_cluster | 333.5 | 298.1 | −11% | 55.7 → 23.7 |
| helix_tower | 77.9 | 69.8 | −10% | 1.6 → 0.7 |
| thousand_spheres | 165.4 | 136.3 | −18% | 72.7 → 31.2 |

Build times are essentially unchanged (plan and bake do the same work; the
packing only shrinks the upload).

## Negative results (kept so nobody repeats them)

### AABB fast path for leaf intervals — reverted

Idea: for a leaf whose AABB is disjoint from the query block, return
`[distance-to-AABB, max-corner-distance + AABB diagonal]` instead of
interpreting the leaf's tape. Measured **2× faster descent** (1k: 313 → 158 ms,
10k: 3.7 → 2.3 s) and a *smaller* tape corpus.

It breaks `allocated_bricks_all_touch_the_surface`. The tighter lower bounds make
sibling intervals numerically closer, so `smooth_min`'s interval rule
(`min − k/4` inside the blend band) dips below zero and the planner allocates an
extra shell of empty bricks — the exact regression the plan calls out for
`menger2` ("97% of the bake work"). Trading bake waste for plan speed is the
wrong direction, so it is reverted. A correct version needs the smooth-interval
rule tightened first.

### Bounded same-frame edit wait (probe)

Stepping a queued edit again inside the same frame while its worker finishes
reduces transaction latency but spends frame time. On the region walking cutter:

| In-frame wait | Advances | Transaction p50 | Frame p50 / p95 | Age p95 |
|---:|---:|---:|---:|---:|
| 0 (default) | 99 | 42.4 ms | 8.5 / 19.2 ms | 97 ms |
| 2 ms | 99 | 41.4 ms | 8.5 / 19.6 ms | 99 ms |
| 4 ms | 100 | 42.6 ms | 8.7 / 21.5 ms | 102 ms |
| 8 ms | **136** | **31.0 ms** | 15.9 / 24.0 ms | 101 ms |
| 12 ms | 149 | 31.4 ms | 24.2 / 28.4 ms | 88 ms |
| 20 ms | **248** | **29.7 ms** | 33.8 / 38.9 ms | 95 ms |

The 8 ms point is the only one with a normal median frame, but it still misses
the p95 budget. This is an opt-in benchmark probe (`SDF_ANIM_SYNC_EDIT=1`), not
a product default. It shows that cutter freshness can be bought with frame
time, but not that the current transaction path can meet both. Raw summaries:
[`harness/perf/experiments/ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

### Cutter cadence is revision-bound (2026-11-22)

Under production region coverage the walking cutter publishes 99–101 times per
300 frames, about one revision every 60 ms, with display age p95 around 97 ms.
These changes did not move it:

| Change | Cutter advances | Age p95 | Frame p95 |
|---|---:|---:|---:|
| baseline | 100 | 97.3 ms | 19.2 ms |
| detail off | 100 | 100.0 ms | **11.5 ms** |
| edit-first (`SDF_ANIM_COMBINE=1`) | 99 | 97.9 ms | 19.3 ms |
| one edit worker thread | 101 | 99.9 ms | 20.6 ms |
| two/four/eight worker threads | 99–100 | 97.3–99.7 ms | 19.2–20.4 ms |
| interleaving on | 94–95 | 107 ms | 19.0 ms |

Detail improves the frame tail but not cadence. Worker thread count is
immaterial once the planner rebind is included. An AC re-run reproduced the
cadence (97 advances, ~64 ms interval, age p95 122 ms), so the absolute age
varies with host state but the revision rate does not.

The pipelined windowed viewer was not faster in the same probe: 180 frames in
11.2 s, 36 distinct cutter sequences (95 desired), and 36 recenters. Its frame
period is dominated by the 2560×1600 surface/compositor in this environment,
so the benchmark's higher 16/s is not a serial-fence artifact being hidden by
the viewer. The limiter is the per-revision scene rebind/planning path, so the
next step is incremental planner updates for changed handles rather than more
scheduling tuning. Raw trace:
[`harness/perf/experiments/ac_streaming_2026-11-22/viewer_walk.csv`](harness/perf/experiments/ac_streaming_2026-11-22/viewer_walk.csv).

The animation summary now reports admission→publication directly:
**p50 42.4 ms, p95 45.2 ms, max 64.8 ms** on the 300-frame region run. That is
the baseline any incremental-planner change must beat. Summary:
[`ac_streaming_2026-11-22/txlat.json`](harness/perf/experiments/ac_streaming_2026-11-22/txlat.json).

Worker parallelism does not move it: 1/2/4/8 edit workers all measured
admission→publication p50 **42.4–42.9 ms** and p95 **45.8–46.2 ms**, with
99–103 cutter advances. The transaction rate is set by the publish pipeline and
frame cadence, not by worker throughput. Summaries:
[`ac_streaming_2026-11-22`](harness/perf/experiments/ac_streaming_2026-11-22).

### Incremental stable-handle occupancy — not landed (2026-11-23)

Four bounded implementations of option 2 were measured on the region walking
cutter:

| Attempt | Transaction p50 / p95 | Cutter advances | Correctness |
|---|---:|---:|---|
| baseline | 42.3 / 45.0 ms | 99–100 | green |
| skip “inside cutter”, wrong list index | **38.6 / 41.3 ms** | 100 | fails two GPU fresh-build tests (3.1/3.9 m depth) |
| corrected full skip + fine-patch protection | 42.3 / 44.8 ms | 99 | green, no gain |
| same skip, levels 2+ only | 42.3 / 45.1 ms | 99–100 | green, no gain |
| one warm `CellPlanner` per worker | 43.6 / 47.6 ms | 100 | green, slower |

The 38.6 ms result was an indexing artifact: `EditChange.position` is the
authored-suffix index, so the skip was testing the base edit. Offsetting by
`base_len` and protecting pinned fine-patch bounds restores correctness but
removes the gain. Under the detail-on product, the cells that can be skipped
are mostly covered by fine patches; the unprotected cells do not move the
transaction.

Planner pooling confirms worker planner construction is not the bottleneck.
The premise that occupancy replanning dominates the 42 ms transaction is false
in this configuration. The trace breakdown per admitted revision is admission
**0.43 ms p50**, stream update CPU **10.2 ms p50** (detail 4.8, corpus 1.3,
plan 0.02), render **6.1 ms p50**, and the revision occupies about three
display frames. A different incremental-planner design would not move those
three frames; a one-revision-in-flight pipeline change is required.


### Separate fine-detail frame budget — reverted

Capping fine-patch bakes per stream step at 256/512/1024/4096 jobs left frame
p95 at roughly 19 ms and the walking cutter at 99 advances / ~97 ms p95 in all
four cases. Disabling detail entirely lowered frame p95 from 18.6 to 11.5 ms but
did not change cutter freshness, confirming the cutter is transaction-latency
bound rather than detail-bake bound. The knob was reverted.

### Dense publication bitset — reverted

Replacing the per-publication `BTreeSet` slot bookkeeping with `Vec<bool>`
bitmaps cut the host publish-core stage in isolation, but camera publication
count and the frame tail did not improve, so it was reverted. The probes ran
during a battery-degraded session and their exact numbers are not used. A
reusable generation-stamped slot table is the way to retry this without the
per-publication allocation tail.

### Camera velocity lead — reverted

A gated velocity lead (disabled while an edit revision is queued, capped at
2 m, `SDF_ANIM_LEAD_MS`) was expected to prefetch near coverage. It did not
produce a publication gain and increased planning cost, so it was reverted
without adoption. The probe ran during a battery-degraded session, so its
numbers are omitted. A stable near-eye margin needs spatial prefetch or
residency, not a focus offset; do not re-land this as a lead.

### Smaller per-scene register array — rejected

The interpreter declares `var regs: array<f32, MAX_REGS>` with `MAX_REGS = 128`
for every scene. Injecting the scene's real register count (e.g. 12) into the
shader preamble looked like a free occupancy win. It is **30% slower**
(min-of-3 interleaved: 21.3 ms → 27.8 ms on `csg`): a small dynamically indexed
array gets promoted out of the scratch frame, which costs more than the
occupancy saves. `MAX_REGS` stays 128.

### Removing the coverage scan — rejected

Disabling it entirely is **3×** on `thousand_spheres` (285 → 96 ms) and ~25% on
`csg`, but it is the crack safety net for grazing rays. Kept, just cheapened.

## Walls

### 10k primitives: per-brick tapes do not scale

| scene | bricks | unique tapes | tape corpus | plan |
|---|---:|---:|---:|---:|
| thousand_spheres (1k) | 140,528 | 44,783 | 3.6M instr (69 MB) | 0.36 s |
| ten_thousand_spheres | 206,768 | 212,640 | **94.2M instr (1.8 GB)** | 3.6 s |

At 10k the corpus exceeds the 6M-instruction budget by 16×; the fallback is one
global tape (188,759 instructions) for every brick, which makes the bake time out
(`wgpu` submission timeout) and the trace hopeless. Packing helps the GPU side
(94.2M × 8 B = 754 MB) but not the host side.

Why it is inherent: a 64³ brick grid over an N-primitive scene has
`(64/N^(1/3))` cells per primitive spacing, so a 7-cell brick always sees ~10–20
primitives. `bricks × primitives-per-brick` grows with N.

**The fix is Phase 6's active lists**, not a bigger budget: one shared tape plus
a per-brick primitive list, evaluated with a loop, instead of a re-compiled tape
per brick. That is the next structural step (see below).

### Build time is dominated by the descent

With `plan_bricks_only` vs `build_brickmap`:

| scene | descent | tape compile + assemble |
|---|---:|---:|
| thousand_spheres | 313 ms (80%) | 76 ms |
| ten_thousand_spheres | 2.27 s (58%) | 1.67 s |

So build-time work should start at the descent (leaf interval evaluation), not at
tape compilation. The AABB fast path above was the right target and needs the
smooth-interval fix to be usable.

## Simple sun shadows (opt-in)

Implemented 2026-11-22 as one hard visibility ray per primary hit, inline in
`clipmap_trace.wgsl`. No G-buffer, history, or extra pass. `SDF_SHADOWS=1`
enables it; `SDF_SHADOW_DISTANCE`, `SDF_SHADOW_BIAS`, and
`SDF_SHADOW_FADE_H` tune the cap, normal offset, and coarse-level fade.

`clipmap_measure`, 1280x720, `hero_eye`, three renders per run:

| Run | render p50 | p95 |
|---|---:|---:|
| Shadows off | 12.8 ms | 17.6 ms |
| Shadows on | 13.9 ms | 22.6 ms |
| Shadows on, shadow debug capture | 13.9 ms | 19.4 ms |

The 3-sample p95 is noisy; the p50 delta is ~1.1 ms. At 1920x1080 the
12-warm-up/72-frame static profile measured **23.9 ms p50 / 25.1 ms p95**
without shadows and **33.8 ms p50 / 34.1 ms p95** with them: the full-res ray
adds ~9.9 ms p50, so 1080p is not a 60 fps target for this version. The
720p result is the usable tier. Next optimization is an any-hit, no-normal
traversal; the current implementation reuses the nearest-hit `trace` and
pays for a blocker normal.

Captures: `artifacts/clipmap_shadow_demo_{off,on,mask}.png` (ground box +
resting sphere), plus `artifacts/clipmap_shadow_hero_eye_off.png`,
`clipmap_shadow_hero_eye_on.png`, and `clipmap_shadow_mask_hero_eye.png`
(debug mask). The GPU test `crates/sdf-gpu/tests/shadows.rs` covers flat-ground
acne and a sphere shadow.

```sh
SDF_SHADOWS=1 SDF_CLIPMAP_POSE=hero_eye SDF_CLIPMAP_WIDTH=1280   SDF_CLIPMAP_HEIGHT=720 SDF_CLIPMAP_CAPTURE=artifacts/clipmap_shadow_hero_eye_on.ppm   cargo run --release -p sdf-gpu --example clipmap_measure -- /tmp/shadow.json

SDF_SHADOWS=1 SDF_CLIPMAP_DEBUG=shadow SDF_CLIPMAP_POSE=hero_eye   SDF_CLIPMAP_WIDTH=1280 SDF_CLIPMAP_HEIGHT=720   SDF_CLIPMAP_CAPTURE=artifacts/clipmap_shadow_mask_hero_eye.ppm   cargo run --release -p sdf-gpu --example clipmap_measure -- /tmp/shadow-mask.json

SDF_SHADOWS=1 cargo run --release -p sdf-gpu --example clipmap_static_profile -- --native hero_eye
```

## GPU brick classification (opt-in, 2026-11-24)

`SDF_GPU_CLASSIFY=on` moves per-brick occupancy, active lists, slot choice, map
patches, and bake jobs onto the GPU. The CPU still projects dirty boxes,
reserves a run set of atlas slots, publishes, and retires. The transaction is
one command buffer: classify → compact → mode-4 bake → row-run atlas copies.
`shadow` runs the CPU plan unchanged and compares the GPU's answer.

Measured on the 1,503-edit large world (M4 Pro, wgpu 25), wall clock around
encode + submit + fence:

| Case | Candidates | Median |
|---|---:|---:|
| Edit-shaped | 847 | 9.9–11.4 ms |
| Camera-shaped | 35,000 | 15.7–17.3 ms |

The 847-cell case evaluates 1,698 tape intervals and takes 54k distance
fast-path drops, so the hierarchy is pruning: it is not folding 1,503 edits per
brick. The gap between the two cases is small because a fixed ~13-dispatch
submission dominates; an empty submission costs about 2 ms on this machine.
These are upper bounds that include submission and the fence, not kernel time.
The design's 0.5 ms / 3 ms GPU-time gates are therefore **not yet
demonstrated**; on-device timestamps are the next measurement. Correctness is:
an edit publishes and matches the field oracle, and a 31k-candidate recenter
publishes in one `stream_step` and matches a fresh stack.

The CPU planner's occupancy descent is meanwhile 117 ms and the whole worker
55 ms for the 847-brick edit, so the accelerator removes the term it targets
even before the kernel is tuned.

```bash
# full streaming suites through the GPU classifier
SDF_GPU_CLASSIFY=on cargo test -p sdf-gpu --test clipmap_stream --test clipmap_edits

# timing gate (ignored by default)
cargo test -p sdf-gpu --lib classify::tests::classifier_gate_timings -- --ignored --nocapture
```

See [`docs/gpu-brick-classification.md`](docs/gpu-brick-classification.md) §13
for the deviations (world-space arithmetic, deferred map publication, largest-
first run selection) and remaining work.

## Next steps, in order

1. **Tighten the smooth interval rule** so a tight lower bound cannot invent a
   zero, then re-land the AABB leaf fast path (2× descent).
2. **Per-brick active lists** (Phase 6): one global tape + a compact per-brick
   primitive list, replacing the per-brick tape corpus. This is what makes 10k
   bakeable and bounds memory.
3. **Sign-pruned trace tape** (Phase 4's dual-tape note): value-exact tapes cost
   `menger2`/`smooth_maze` ~40% render time; keep a sign-pruned tape for the
   trace and a value-exact tape for the bake.
4. **WGSL codegen** for the tape interpreter (~0.24 ms per tape instruction per
   720p frame is the ceiling for every scene above; Phase 8).
5. **Incremental updates** (Phase 5) on top of a cheaper plan/descent.
6. **GPU classification kernel time and dispatch count** (2026-11-24): add
   on-device timestamps to the classifier passes, then merge or eliminate
   dispatch boundaries until the §7.3 GPU-time gates are measured rather than
   bounded by submission latency.

## Reproduce

```bash
# baseline after this pass
SDF_PERF_NOTES="M4 Pro" cargo run -p sdf-gpu --example brickmap_measure --release -- \
  harness/perf/brickmap_v1.json csg smooth_blob smooth_maze menger2 trefoil_knot \
  orb_cluster helix_tower thousand_spheres

# teacher interpreter
cargo run -p sdf-gpu --example bench_720p --release

# parity gates
cargo test -p sdf-gpu --test brickmap
bash ci/metal_verify.sh

# Continuous animation baselines (Milestone A). The summary is the first
# argument, the per-frame JSONL trace the second.
SDF_ANIM_SCENARIO=trailing_union SDF_ANIM_FRAMES=300 SDF_ANIM_WIDTH=1280 \
  SDF_ANIM_HEIGHT=720 \
  cargo run --release -p sdf-gpu --example clipmap_animation -- \
  harness/perf/clipmap_animation_trailing_union_1280x720.json \
  harness/perf/clipmap_animation_trace_trailing_union_1280x720.jsonl
SDF_ANIM_SCENARIO=four_movers SDF_ANIM_FRAMES=240 SDF_ANIM_WIDTH=1280 \
  SDF_ANIM_HEIGHT=720 \
  cargo run --release -p sdf-gpu --example clipmap_animation -- \
  harness/perf/clipmap_animation_four_movers_1280x720.json \
  harness/perf/clipmap_animation_trace_four_movers_1280x720.jsonl
SDF_ANIM_SCENARIO=movers_and_camera SDF_ANIM_MODE=realtime SDF_ANIM_FRAMES=240 \
  SDF_ANIM_WIDTH=1280 SDF_ANIM_HEIGHT=720 \
  cargo run --release -p sdf-gpu --example clipmap_animation -- \
  harness/perf/clipmap_animation_movers_and_camera_realtime_1280x720.json \
  harness/perf/clipmap_animation_trace_movers_and_camera_realtime_1280x720.jsonl

# Phase 8 workload (control, edits, and 10k-edit stress)
SDF_EDIT_CONTROL=1 SDF_EDIT_FRAMES=240 SDF_EDIT_WIDTH=1280 SDF_EDIT_HEIGHT=720 \
  cargo run --release -p sdf-gpu --example clipmap_edit_stress -- \
  harness/perf/clipmap_edit_stress_world_control_1280x720.json
SDF_EDIT_FRAMES=240 SDF_EDIT_WIDTH=1280 SDF_EDIT_HEIGHT=720 \
  cargo run --release -p sdf-gpu --example clipmap_edit_stress -- \
  harness/perf/clipmap_edit_stress_world_edits_1280x720.json
SDF_EDIT_SCENE=stress SDF_EDIT_FRAMES=120 SDF_EDIT_WIDTH=1280 SDF_EDIT_HEIGHT=720 \
  cargo run --release -p sdf-gpu --example clipmap_edit_stress -- \
  harness/perf/clipmap_edit_stress_stress_edits_1280x720.json
```
