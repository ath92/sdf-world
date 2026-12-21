# Multi-level clipmap core (Phase 6)

**Status:** landed on `feature/clipmap-core`, 2026-11-16. This is the Phase 6
slice of [`PLAN.md`](../PLAN.md) §6: level geometry, a shared-atlas bake, and
fine-to-coarse field-only traversal for the 2 km world. Camera-following
streaming (recentring without a rebuild) is Phase 7; see
[`clipmap-streaming.md`](clipmap-streaming.md).

**What it renders:** the real `large_world_2km` edit list (~1,503 edits), nine
nested `64³` brick grids around a focus point, one `512³` R8 atlas, lossy
trilinear hits. At 1080p the committed poses render in 6–33 ms on the reference
M4 Pro; the static build is ~0.5–1.0 s of planning plus ~0.7–2.0 s of baking.
The Phase 7 stream replaces that with an atomic edge update; see
[`clipmap-streaming.md`](clipmap-streaming.md).

![Two-kilometre clipmap at the hero pose](../artifacts/clipmap_large_world.png)

---

## 1. Level geometry

For level `L`:

```text
extent_L    = base_extent * 2^L             // 16 m base
brick_L     = extent_L / 64                 // 8³ samples, 7³ cells
cell_L      = brick_L / 7                   // one voxel
origin_L    = round((focus - extent_L/2) / brick_L) * brick_L
```

The origin snaps to **whole bricks of that level**, so a focus move only shifts
bricks and never resamples an existing one (PLAN §6.2). The CPU type lives in
[`sdf-core::clipmap`](../crates/sdf-core/src/clipmap.rs); tests pin the table
against PLAN §6, the half-brick centring tolerance, and whole-brick movement.

| Level | Extent | Cell | Brick |
|---:|---:|---:|---:|
| 0 | 16 m | 3.6 cm | 25 cm |
| 1 | 32 m | 7.1 cm | 50 cm |
| 2 | 64 m | 14.3 cm | 1 m |
| 3 | 128 m | 28.6 cm | 2 m |
| 4 | 256 m | 57 cm | 4 m |
| 5 | 512 m | 1.14 m | 8 m |
| 6 | 1024 m | 2.29 m | 16 m |
| 7 | 2048 m | 4.57 m | 32 m |
| 8 | 4096 m | 9.14 m | 64 m |

The stack reaches ±2048 m, which is the settled 2 km draw distance; no tenth
level.

`fitted()` applies one policy: a scene no larger than 64 m gets a base extent of
1.25 × its largest dimension (at least 0.5 m) and is centred on its own bounds,
while larger scenes keep the 16 m eye-centred world stack. Without this, the
`csg` preset (2.65 m across) would get 0.25 m bricks where the single-cascade
brickmap fits 3 cm ones, which reads as a resolution regression. The viewer uses
`fitted()` for every scene; the benchmark example builds the world stack
explicitly.

## 2. Ownership: full nested first, ring behind a flag

`Coverage::FullNested` plans every level over its whole cube, including the
centre. It is the debugging/measurement mode PLAN §6.3 asks for; traversal still
sources each point from its finest level (see the shell rule below).

`Coverage::Ring` gives level 0 the centre and level `L > 0` only its cube minus
level `L − 1`'s *actual* snapped cube. The planner drops bricks that lie wholly
inside the finer cube and keeps every brick that straddles the boundary, which
is PLAN's one-brick overlap. Subtracting the immediate neighbour is exact: a
level doubles in extent, so the finer cube is strictly inside the coarser one
even with independent snapping (the snap is at most half a brick, the nesting
margin is half the finer extent).

Measured at `hero_air`, `seed = 0`, `density = 1.0`:

| Coverage | Bricks | Atlas share |
|---|---:|---:|
| Full nested | 88,133 | 33.6 % of 512³ |
| Ring | 69,368 | 26.5 % |

Ring removes 21 % of the payload, almost all of it in the outer levels. Full nested is
kept as a selectable planning mode (`SDF_CLIPMAP_COVERAGE=full`) for A/B work.

**Traversal always owns the centre through the fine levels**, even when the
plan is full nested: both modes clip each level to the shell outside its finer
neighbour. Planning a coarse level through the centre and then sourcing a ray
from it only where the fine level missed is unsound in practice — a 64 m brick
over a 60 m tower becomes a wall in the sky. With shell clipping the two modes
agree except for a handful of shell-boundary pixels (9 of 921,600 in the 720p
comparison; the regression test allows two 160×120 pixels); the full plan is now
a memory/plan-time comparison, not a different picture.

## 3. Atlas and slots

One `512³` R8 atlas (128 MB) holds every level's bricks. Slots are **level-major
and dense**: level `L`'s slot `i` is global slot `slot_base[L] + i`, so

- the atlas brick coordinates are `slot % 64, (slot/64) % 64, slot/4096`;
- per-brick metadata is indexed by the global slot;
- the per-brick active-list range table is indexed by the global slot;
- each level's pointer grid stores the *global* slot, not a level-local one.

`ClipmapPlan::plan` fails with `AtlasCapacity` rather than dropping bricks when
the total does not fit (PLAN §5.2). The renderer keeps one 8 MB metadata array
sized to the live slot count, not to the atlas capacity.

## 4. Bake: one edit corpus, per-level active lists

The bake is the Phase 5 product path (`PLAN.md` §4.3), not per-brick pruned
tapes. `ClipmapBake` compiles every edit's subtree once, then walks each level's
planned bricks and asks the edit BVH for that brick's active edits under the
interval-dominance policy. References are laid out level-major in the same
packed format as the single-cascade active-list path:

```text
instrs = [refs][every edit's tape]
consts = [every edit's constants][that edit's k]
info   = [one range per global slot][per-edit tape info]
```

Each level is baked with one dispatch over its global slot range
`[slot_base, slot_base + slots)`. The bake shader's end-of-range is now an
explicit `bake_info.z` rather than `grid_info.y`, because the active-list
consumer needs the *global* slot count for its edit-info offset while the
dispatch covers only one level. That is the only change to the shared bake
shader, and the single-cascade path passes `base + count` for the same value.

## 5. Correctness: boundary faces, torus holes, and compact scenes

**A surface exactly on a brick face needs a solid-side brick.** Interval
arithmetic can put the solid-side brick's upper bound a few ULPs below zero when
the surface lies exactly on its face. The planner then drops the brick, the
air-side brick stores an all-positive R8 field, and a ray falls through the
surface until it hits the next occupied brick inside the solid. That reads as a
hole into a hollow shell: the `csg` preset's box front did exactly this at
base 16 because the face is lattice-aligned.

The fix is a `ZERO_MARGIN_H` slack of 1e-3 voxels on the planner's zero test, in
both the full-build and incremental descents. It only ever *keeps* bricks that
come within that slack of a surface, so it is conservative.

Two tests pin it: a CPU plan test asserts the solid-side brick survives for the
`csg` box, and a GPU test renders that scene and requires the clipmap depth to
track the teacher (IoU > 0.99, < 2 % of shared hits more than 5 cm deep). Both
go red with the margin removed — the GPU test reports 11 % of pixels on the
wrong surface.

**A torus hole is not solid.** The active-list fold culls an edit when an
interval proves it cannot win, and `Node::interval`'s fallback for a primitive
was built from its AABB and its inradius. For a torus the inradius is the hole
radius, so a brick inside the hole — where the field is *positive* — was
reported as negative (interval `[-0.66, -0.31]` for a torus whose hole value is
`+0.66`). The fold then treated the already-positive accumulator as solid and
dropped the later smooth unions. In `scaled_rings` that removed the upright
ring and the centre sphere wherever the flat ring's hole covered them: the
gaps that looked like a subtraction node.

The torus now has its own interval, computed from the radial and axial ranges
of the box (`sqrt((rho - R)^2 + y^2) - r` is monotone in each over a box). The
generic fallback also uses the primitive's own centre value plus the box
radius for its upper bound, which stays correct for any 1-Lipschitz shape and
is identical to the old bound for convex primitives. A CPU test asserts the
hole interval is strictly positive and the brick's active list is all three
edits; a GPU test renders `scaled_rings` and tracks the teacher (IoU > 0.99,
< 2 % missed).

![Scaled rings on the fitted clipmap](../artifacts/clipmap_scaled_rings.png)

*`scaled_rings` after the torus-interval fix. Before it, the upright ring and
sphere were cut away inside the flat ring's hole.*

**Full nested traversal no longer duplicates the centre.** See §2: both
coverage modes clip to shells, so a coarse level cannot draw a false surface
where a finer level correctly sees sky.

The planner is shared with the single-cascade brickmap, so nine curved golden
scenes (`torus`, `smooth_blob`, `smooth_cut`, `smooth_intersect`,
`sculpted_block`, `lattice_smooth`, `smooth_ring`, `trefoil_knot`,
`orb_cluster`) had their plan fingerprints re-pinned. Their 160×120 golden
images are unchanged; the extra bricks are conservative.

**Compact scenes must not use the world stack.** The fitted policy above is part
of the fix, not a convenience: a 2 km stack on a 2 m object is 0.25 m bricks.
With the fitted stack the `csg` clipmap matches the teacher at 640×480 (PSNR
47.4 dB against the single cascade's 48.1 dB) and no longer shows the blocky
ridges or the hollow box.

![CSG on the fitted clipmap](../artifacts/clipmap_csg.png)

*The `csg` preset on the fitted clipmap (3.3 m base, 9 levels). The box is solid
and the cylinder cut is clean; before the fix this was a hollow, ridged shell.*

## 6. Traversal

`Ray → per-level shells → DDA → lossy march`:

1. `trace` loops levels fine-to-coarse. Each level is clipped to its AABB and,
   in ring mode, minus the finer cube (a crossing can split the interval into
   two shells).
2. `trace_level` walks the level's 64³ pointer grid with a DDA and calls
   `march_brick` for occupied cells.
3. `march_brick` is the field-only path from PLAN §5.5: trilinear R8 samples
   are the surface, hit placement interpolates the epsilon crossing, and a
   bounded field-only scan closes grazing silhouettes. At the hit, the shader
   blends baked normals or computes the field gradient. There is no tape
   evaluation on the hit path.

**Coordinates are focus-relative.** The camera and every level origin are
uploaded relative to `Clipmap::focus`, so the f32 shader works with numbers near
the camera even at ±2 km. The bake metadata is in world coordinates; the tracer
therefore derives each brick's AABB from the level descriptor instead of mixing
frames. That is also why the hit returns `t` (a distance) rather than a world
position.

### Hit normals

`ClipmapRenderConfig::normals` picks the hit normal. `Field` (the renderer default) is
the analytic gradient of the R8 trilinear interpolant: the hit cell's four
tangential corner pairs are differenced forward and blended, so the normal
carries a forward-difference bias of roughly `h/(2R)` and an R8 quantisation
floor near 1°. `Atlas` (selected with `SDF_CLIPMAP_NORMALS=atlas`) bakes a
per-corner normal at every field sample using central differences of the
*unquantised* bake samples. Six 8×8 face planes supply the one-voxel halo
needed at brick boundaries (384 additional samples per brick). In regions
affected by sampled deformation fields, the centered stencil widens to span
approximately one displacement lattice cell, up to four voxels on either
side. The width fades with local displacement and follows the ordered CSG
fold's winning operand or smooth blend. Each brick evaluates only as many
halo layers as its widest stencil needs. Coarse levels whose ordinary stencil
already spans the displacement cell skip the adaptive work. The trace blends
8 normals at the hit, exactly like the field value. Edit reuse bounds include
the halo, while R8 quantisation uses the 512 interior samples.

The following historical measurements used one-sided face stencils on the
2 km world against the tape-exact teacher, restricted to smooth non-grazing
patches where a normal is well posed
([`clipmap_normals_measure`](../crates/sdf-gpu/examples/clipmap_normals_measure.rs),
1280×720 for cost, 480×270 for quality; JSON in [`harness/perf`](../harness/perf)):

| Pose | field p50/p95 | atlas p50/p95 | shade step p99.9 | bake | footprint |
|---|---|---|---|---|---|
| `cave` (curved, all L0) | 0.96° / 2.08° | **0.09° / 0.19°** | 3.50% → **0.27%** | 582 → 606 ms | 298 → 810 MB |
| `hero_eye` | 0.02° / 7.38° | 0.32° / 12.76° | 27.5% → 21.9% | 701 → 797 ms | 298 → 810 MB |
| `hero_air` | 0.00° / 0.02° | 0.32° / 0.32° | 21.4% → 19.2% | 574 → 667 ms | 297 → 809 MB |
| `far_eye` | 0.00° / 2.27° | 0.32° / 6.14° | 16.6% → 17.9% | 438 → 509 ms | 296 → 808 MB |

![Hit normals on coarse levels](../artifacts/clipmap_lod_normals.png)

*Offline sphere study: the field gradient's forward-difference bias turns each
coarse level into one flat quad per voxel; a per-corner normal blended at the hit
does not.*

![Hit normals, cave pose](../artifacts/clipmap_normal_atlas.png)

The native viewer defaults to the analytic gradient. `SDF_CLIPMAP_NORMALS=atlas`
selects the baked atlas, and `P` shows the active source. The browser defaults to
the baked atlas and accepts `?normals=field` for the analytic gradient. At 8×
contrast the dome from the default hero pose shows the difference the eye is not
meant to see: the field path's shading is a per-voxel checkerboard, the atlas is
smooth.

![Viewer A/B at 8x contrast](../artifacts/clipmap_normal_atlas_app.png)

What the numbers say:

- **Curved surfaces win big.** The cave is one smooth rock wall at level 0: the
  atlas removes the R8 quantisation floor (0.96° → 0.09° p50) and the visible
  per-voxel shading mottle (3.5% → 0.27% neighbour steps). The compact CSG test
  scene shows the same at 5.8× (`gpu_normal_atlas_beats_the_field_gradient`).
- **Flat surfaces lose a little.** A plane's R8 forward difference is *exact*, so
  the field path reports 0.00° where the atlas pays a 0.32° RGB8 encoding floor.
  That is invisible in shading, but it is why the whole-image aggregates on the
  large world are a wash: most of that world's pixels are flat ground, walls and
  roofs.
- **Sub-voxel geometry is ill-posed for both.** The coarse-level tails are
  dominated by rails and rocks thinner than a voxel and by box creases, where a
  sub-voxel shift flips the normal to another face. Neither source fixes that;
  it needs resolution, not filtering.
- **Cost.** Render time is unchanged inside the ±2 ms run-to-run spread (mean
  14.0 → 13.6 ms at 720p over the six poses, seven samples each): the atlas path
  swaps the gradient's mix chain for eight cached texel loads. The bake costs
  5–16% more (mean 10%) with the historical one-sided face stencil. The
  centered stencil additionally evaluates the six face halos. A 3D *storage*
  texture needs a 4-byte format, so the atlas is `4 · 512³` = 512 MiB and the footprint goes from
  ~298 MB to ~810 MB. That 810 MB is inside the 1.5 GB acceleration budget on the
  24 GB reference. The browser falls back to the field gradient if the device's
  buffer size limit is too low to initialize the normal atlas.

With centered face stencils, the six-Grab normal atlas regression compared
7,358 shared-face samples with zero encoded channel difference. In a browser
WebGPU A/B on Clay Sphere at 1280×720 (eight repeated overlapping Grabs), the
visible straight brick-face bands diminished. The RMS of horizontal and vertical
RGB second differences in the 175×175 affected-region crop fell by 29%.
Median total GPU bake time per gesture rose from 0.23 to 0.34 ms.
Median enqueue-to-fine-convergence time was approximately 81 ms in both runs. The displacement lattice remains
trilinear, so deformation-lattice normal variation can still be visible.

With the deformation-aware stencil, a WebGPU A/B on Clay Sphere at 1280×720
using twelve overlapping 0.80 m-radius Grabs reduced the RMS of three-pixel
RGB second differences in a 125×230 normal-view crop from 4.03 to 1.97 (51%).
Median total GPU bake time per gesture rose from 2.42 to 6.16 ms, while median
enqueue-to-first-submit time was 35 vs 34 ms and fine-region convergence was
401 vs 396 ms. The initial browser GPU backpressure also lasted approximately
one second longer in this run. The GPU regression covering a deformed sphere
and a subsequent smooth union found zero encoded channel difference across
8,602 shared-face normal samples and at most one channel step of error against
the CPU stencil.

A lower-memory option for constrained targets would write field and normal
into a single `Rgba8Unorm` atlas (field in `R`, normal in `GB` in the
`[0,1]` encoding above), dropping the 128 MiB R8 atlas and 128 MiB staging
buffer for a net +256 MiB instead of +512 MiB.

A 2-byte (`Rg8Unorm`) atlas does not help: the copy path needs 256-byte-aligned
rows, so its staging buffer lands it at the same footprint.

## 7. Debug views and counters

- `DebugView::Level` (`SDF_DEBUG=level`, or the viewer's Debug menu) colours the
  hit by owning level: level 0 is dark grey, level 1 red, level 2 green, level 3
  yellow, level 4 blue, level 5 magenta, level 6 cyan, level 7 white. Level
  boundaries and duplicate coverage are obvious in this view; other backends fall
  back to the SDF view for it.
- The performance window (**P**; hidden by default) shows a **clipmap occupancy
  panel** on this backend: atlas used/free slots with a progress bar, and per-level
  brick counts. The same data is in `ClipmapStats` for tools and tests.
- Per-pixel counters report bricks entered, level segments entered, and coverage
  scans; `harness/perf/clipmap_seed0.json` records them per pose.

![Level colouring](../artifacts/clipmap_levels.png)

## 8. Measured

Reference Apple M4 Pro (Metal), 1920×1080, `seed = 0`, `density = 1.0`, ring
ownership, full rebuild per pose. Raw data:
[`harness/perf/clipmap_seed0.json`](../harness/perf/clipmap_seed0.json).

| Pose | Bricks | Plan | Bake | Render p50 | p95 | Atlas | Bricks/ray |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hero_eye` | 98,519 | 1.05 s | 1.69 s | 31.2 ms | 32.3 | 37.6 % | 7.01 |
| `hero_air` | 69,368 | 0.86 s | 1.53 s | 27.6 ms | 32.7 | 26.5 % | 4.28 |
| `mid_air` | 29,282 | 0.62 s | 0.72 s | 32.9 ms | 38.0 | 11.2 % | 3.67 |
| `far_eye` | 66,759 | 0.58 s | 0.77 s | 33.0 ms | 39.3 | 25.5 % | 6.78 |
| `edge_out` | 59,532 | 0.55 s | 0.81 s | 26.6 ms | 29.0 | 22.7 % | 2.54 |
| `cave` | 99,144 | 1.01 s | 1.77 s | 6.4 ms | 11.5 | 37.8 % | 1.61 |

Each renderer holds the 128 MB atlas plus a 128 MB bake staging buffer, so the
measured footprint is ~280 MiB per pose including metadata and the packed edit
corpus (`persistent_bytes` in the JSON).

Reading the numbers:

- **The atlas is not the constraint.** The worst pose uses 38 % of a 512³ atlas
  with no eviction, matching the capacity estimate in
  [`large-world-scene.md`](large-world-scene.md) §6.
- **The 60 fps target is Phase 9's.** 1080p p50 is 6–33 ms; the plan does not
  ask Phase 6 to hit 16.7 ms, and the p95 column is three samples per pose, so
  treat the spikes as noise to investigate in Phase 9, not as a regression.
- **Bake is now bake-bound, not plan-bound, at the hero pose.** 1.7 s for
  98,519 bricks at 1080p is a static-build cost; Phase 7 removes the full
  rebuild, and Phase 9 profiles the bake kernel.
- **Plan cost is still the folded-tree descent** (~0.5–1.0 s for nine levels),
  exactly the measurement `large-world-scene.md` §6 predicted. Level 0 at
  `hero_air` is legitimately empty: an aerial focus sees only sky in the fine boxes.

### No-holes gate

`cargo run --release -p sdf-gpu --example clipmap_no_holes -- 160 90` renders
every committed pose twice at 160×90: once with the **GPU teacher** (the folded
1,503-edit tape) and once with the clipmap. It compares hit masks in 8×8 blocks:

- a block where the teacher sees geometry and the clipmap sees none is a hole;
- no block with at least 25 % teacher coverage may be empty (a solid hole);
- hole blocks ≤ 2 % of covered blocks and hit IoU ≥ 0.97 per pose.

The block tolerance is deliberate: sub-cell rails and building corners may
disappear pixel-wise (the documented thin-feature trade), but a whole visible
region may not. Measured on the reference M4 Pro (one run, ~57 s total):

| Pose | Teacher hits | Shared | Missed | False | Hole blocks | Solid holes | IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hero_eye` | 10,559 | 10,454 | 105 | 80 | 1.39 % | 0 | 0.9826 |
| `hero_air` | 14,400 | 14,400 | 0 | 0 | 0.00 % | 0 | 1.0000 |
| `mid_air` | 14,400 | 14,400 | 0 | 0 | 0.00 % | 0 | 1.0000 |
| `far_eye` | 7,710 | 7,655 | 55 | 24 | 0.67 % | 0 | 0.9898 |
| `edge_out` | 4,614 | 4,604 | 10 | 0 | 0.00 % | 0 | 0.9978 |
| `cave` | 14,400 | 14,400 | 0 | 0 | 0.00 % | 0 | 1.0000 |

The gate is wired into `ci/metal_verify.sh` and `scripts/review.sh`.

### Boundary and grazing tests

- `grazing_and_corner_rays_tile_the_shells_without_gaps` (CPU): rays along a
  level face, exactly through a level corner, and starting on the fine cube's
  face. Shells must be sequential, gap-free, and non-overlapping.
- `gpu_camera_on_a_shell_boundary_tracks_the_teacher` (GPU): cameras on a level
  face, on a level corner, and grazing a face, each rendered against the teacher
  at 160×120 with a 1e-4 epsilon; IoU > 0.99 and ≤ 2 % missed/deep pixels.

## 9. Known limitations

- **Compact scenes use the fitted stack, not the 16 m one.** That is deliberate
  and keeps level 0 comparable to a single-cascade fit; the 16 m base is for
  world-scale scenes only.
- **Thin features are chunky, not gone.** A 0.4 m bridge deck at level 0
  (25 cm bricks, 3.6 cm cells) renders cleanly; a 4 cm railing is about one cell
  at level 0 and is a wavy approximation, and beyond 8 m it falls to level 1
  (7.1 cm cells). The cutoff is ~7 cm at level 0, ~14 cm at level 1, and doubles
  per level. This is the documented lossy trade from PLAN §4.5.
- **Sub-cell features can vanish at range.** A CPU-teacher comparison on the
  hero pose (240 rays) found 4 misses and 6 depth differences over 1 m: all of
  them a 4 cm railing at 3–5 m or a building corner within ~0.2 m of a coarse
  cell. The 16 m base halves that cutoff; it does not remove it. That is the resolution limit of the level that owns the point, not a
  traversal error. `scaled_rings` was a real culling bug and is fixed (§5). The no-holes gate allows these pixels but fails on region-sized holes.
- **Full nested is a planning experiment.** It plans duplicate centre bricks
  but traverses the same shells as ring, so it is slower to build and identical
  on screen.
- **Static unless streaming is enabled.** The base renderer still rebuilds the
  stack on `B` (0.5–2 s). The viewer enables the Phase 7 stream by default; see
  [`clipmap-streaming.md`](clipmap-streaming.md) for the recenter model and its
  fast-flight cap.
- **No incremental edits across levels.** A click edit recomposes the scene and
  rebuilds the whole stack. Phase 8 wires the edit BVH into per-level dirty
  regions.
- **No eviction or ring culling by frustum.** If a pose ever exceeds the atlas,
  the build fails loudly (`AtlasCapacity`); it does not evict. Measured worst
  pose is 38 %, so this is headroom, not a blocker.
- **p95 is not yet 60 fps.** Phase 9 owns traversal/bake profiling.

## 10. Reproduce

```bash
# Per-pose plan/bake/render at 1080p, and the committed perf JSON
cargo run --release -p sdf-gpu --example clipmap_measure -- \
  harness/perf/clipmap_seed0.json

# Captures (PPM; convert with sips on macOS)
SDF_CLIPMAP_CAPTURE_DIR=artifacts/clipmap \
  cargo run --release -p sdf-gpu --example clipmap_measure -- /tmp/clipmap.json

# Ring versus full, and a single-level control
SDF_CLIPMAP_COVERAGE=full SDF_CLIPMAP_POSE=hero_eye \
  cargo run --release -p sdf-gpu --example clipmap_measure -- /tmp/full.json
SDF_CLIPMAP_LEVELS=1 SDF_CLIPMAP_POSE=hero_eye \
  cargo run --release -p sdf-gpu --example clipmap_measure -- /tmp/one.json

# A/B a compact scene against the teacher and the single cascade (PSNR, depth)
cargo run --release -p sdf-gpu --example clipmap_compare -- 4 fitted ring csg 8
cargo run --release -p sdf-gpu --example clipmap_compare -- 1 fitted ring golden:scaled_rings 8

# No-holes gate against the teacher (six poses, 160x90, ~1 min)
cargo run --release -p sdf-gpu --example clipmap_no_holes -- 160 90

# GPU oracle, boundary, grid, and compositing tests
cargo test -p sdf-gpu --test clipmap

# Full review bundle (tests, baselines, no-holes gate, clipmap captures)
bash scripts/review.sh

# Viewer: starts on the clipmap for the large world; B rebuilds around the camera
SDF_SCENE=large_world cargo run --release -p sdf-app
SDF_SCENE=large_world SDF_WORLD_POSE=3 cargo run --release -p sdf-app
SDF_SCENE=large_world SDF_DEBUG=level cargo run --release -p sdf-app
```

## 11. Code seams

| Path | Purpose |
|---|---|
| `crates/sdf-core/src/clipmap.rs` | Level geometry, snapped origins, ownership, ray shells, slot-packed plans |
| `crates/sdf-core/tests/clipmap.rs` | Table, snapping, ownership, shell tiling, plan/capacity tests |
| `crates/sdf-gpu/src/clipmap.rs` | Shared-atlas renderer, per-level bake dispatch, trace/render/readback |
| `crates/sdf-gpu/src/clipmap_bake.rs` | Cross-level active-list packing and the CPU oracle |
| `crates/sdf-gpu/src/clipmap_trace.wgsl` | Fine-to-coarse shell traversal, lossy march, level debug view |
| `crates/sdf-gpu/tests/clipmap.rs` | Bake-value oracle, ring/full parity, coarse-level far-field hits |
| `crates/sdf-gpu/examples/clipmap_measure.rs` | Per-pose perf JSON and captures |
| `crates/sdf-gpu/examples/clipmap_compare.rs` | Teacher/single-cascade A/B with depth and PSNR |
| `crates/sdf-gpu/examples/clipmap_no_holes.rs` | Per-pose teacher hit-mask gate for the 2 km world |
| `crates/sdf-app/src/renderer.rs` | `Clipmap` backend and rebuild-on-demand wiring |
| `harness/perf/clipmap_seed0.json` | Committed 1080p baseline |
