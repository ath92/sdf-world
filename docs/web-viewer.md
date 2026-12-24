# Browser sculpting workspace: Wasm + WebGPU

`crates/sdf-web` is the primary product shell for interactive SDF sculpting.
It uses WebGPU through `wgpu`, desktop and touch sculpt controls, and a
timer-driven frame loop. The field-only clipmap provides geometry for both the
sculpt workspace and the world demos. The native `sdf-app` keeps winit/egui
and the debug backends for renderer development and verification.

![Default Clay Sphere workspace](../artifacts/sculpt.png)

## Run it

Requirements: the `wasm32-unknown-unknown` target, `wasm-bindgen-cli` 0.2.100,
and a WebGPU browser (Chrome/Edge 113+, Safari 18+, Firefox Nightly).

```bash
# Build the wasm bundle into web/pkg, then serve web/ on http://127.0.0.1:8080/
./scripts/build_web.sh --serve
```

Or build and serve separately:

```bash
./scripts/build_web.sh
python3 -m http.server 8080 --directory web
```

Open <http://127.0.0.1:8080/>. The page must be served over HTTP(S); `file://`
will not load the wasm module. In **Start sculpting**, choose **New sculpture**
for a fresh clay sphere, select an example to edit a copy, or use **Open file**
to import a `.sdfworld` file. If this browser has saved projects, the three
most recent appear under **My sculptures**. Choose **View all** for the full gallery.
Close the dialog or press Escape to work on the default sphere without creating
a project until you edit it. See
[Sculpt](#sculpt) for desktop and touch controls and brush behavior.

Open `?scene=cake_world` or another world scene to use the world viewer. In
Cake World, click **Start** to begin; on desktop it captures the pointer and
starts walking. The world brush starts in **Smooth subtract** mode with a
**0.5 m** radius and **80%** smoothness.

`--dev` builds an unoptimized wasm binary (fast to compile, much slower to run).

## Controls

The [sculpt controls](#sculpt) are used in all four sculpting scenes. The
controls below apply to the world viewer and renderer demos.

Touch-capable devices and viewports up to **720 CSS pixels** wide start with
walking disabled. Drag with one finger to swivel the view in place. Spread
two fingers to fly forward or pinch them together to fly backward. Each
gesture moves the camera along its view direction and can be repeated to keep
traveling. With a mouse in this layout, left-drag to look, right-drag to pan,
and use the wheel to zoom.

Cake World starts at the same spot on the frosting in touch and desktop
walking modes.

Tap a point in the view to apply the selected brush once. Use **Brush / Shoot**
at the bottom of the view to switch between stamping and firing a ball toward
the tapped point. Use **Add / Subtract** to choose what the brush does, keeping
its current radius and smoothness.

### Desktop controls

| Input | Action |
|---|---|
| Left drag with editing off | Orbit, or look around in walking mode |
| Right drag / Shift+left drag | Pan |
| Wheel | Zoom |
| W/A/S/D or arrow keys | Fly or walk forward/left/back/right |
| Q/E | Fly down/up |
| Shift / Ctrl | 4× / 0.25× fly speed |
| Tap Shift / press B | Shoot a ball |
| R / G | Reset camera / frame the scene |
| V | Cycle debug views (shaded, depth, normal, steps, hit, SDF, level, updates, shadow, brick residency) |
| H | Show or hide the HUD, controls, and help |
| F | Capture the pointer for first-person look (press F again or Esc to release) |
| C | Toggle walking with gravity and distance-field footing |
| Space | Jump from a surface in walking mode |
| Edit select | Off · Add sphere · Cut sphere · Smooth union · Smooth subtract |
| Material select | Inherit · Brushed metal · Polished metal · Copper · Matte plastic for newly added union edits |
| Brush slider | Sphere radius, 0.1–4 m (the keyboard goes to 8 m) |
| Smooth slider | Blend width as a percentage of the radius (smooth modes only) |
| T | Toggle the brush off/on, restoring the last mode |
| Left press / hold with a sphere brush | Stamp one sphere / paint repeated stamps |
| K | Toggle the live Cut pipe, which extends 8 m ahead of the camera. |
| X | Swap add ↔ cut (or smooth union ↔ smooth subtract) |
| U | Toggle between Smooth union and Smooth subtract |
| Z | Undo the last authored edit |
| 1–9 | Brush radius presets: 0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00, 4.00 m |
| `[` / `]` | Shrink / grow the brush radius (0.05–8 m) |

**Pointer lock.** Press **Esc** to release the pointer and **F** to capture it
again. While captured, the mouse turns the view and the brush aims at the
center of the view. With the pointer free, drag the brush over a surface to
paint. The HUD, controls, and help start hidden. The shortcuts at the bottom of
the screen stay visible during play.

The panel exposes the same controls as the native viewer: a six-mode `Edit`
select, brush radius, smoothness, and `Undo edit`. The smooth modes pass
`k = radius × smoothness` to `EditOp::SmoothUnion` / `SmoothSubtract`; at 0 %
they fall back to a hard union/subtract, matching the native behavior. A press
stamps immediately. Holding repeats up to 30 times per second as stream capacity
allows, and release ends the stroke.

The scene, output resolution (540p–1080p), and sun-shadow toggle are in the
panel at the top right. Portrait viewports fill the screen with a portrait
projection at the selected render height. Rotating the screen keeps the camera,
edits, and undo history.

## Sculpt detail and progressive loading

The streaming sculpt editor centers its fine windows on the first surface
under the middle of the viewport. If that ray misses, it uses the orbit
target. Zooming along the same ray keeps the fine bricks over that surface.
Panning or orbiting to a different area can still replace them.

Opening a sculpture first builds the complete coarser levels. The renderer
samples those levels wherever finer cells are unresolved, including during
the first frame. The regional planner fills the fine windows in batches,
even with the camera still. A live GPU Grab pauses stationary background
refinement. Releasing it queues the edit and resumes refinement against the
published sculpture. The atlas size and number of levels are unchanged.

Run this regression check on a served build with a separate Chrome profile.
It checks for a coarse first frame, fine-region publication, and stable L0
residency on a zoom in and out. The timings are CPU submissions measured
from the start of the scene build.

```sh
node scripts/web_smoke.mjs --port 9222 --sculpt-refinement \
  --url 'http://127.0.0.1:8080/?model=microphone&perf=1' \
  --width 1280 --height 720 --out /tmp/microphone.png
```

### Surface focus measurements

Two headless Chrome WebGPU runs per build at 1280 × 720 compared the previous
forward offset with surface focus and progressive startup. Each Grab used
90 moves, a size setting of 40 and a pull of 75% of the projected brush
radius. The cottage scales the effective radius by eight. Times below are
means of two runs and end at CPU submission, before display. The first
committed frame may still use the captured preview. Handoff is the first
frame that can replace it with refined geometry under the brush.

| Scene | Distinct previews/s, before → after | Release to commit, ms | Release to handoff, ms |
| --- | ---: | ---: | ---: |
| Clay Sphere | 55.3 → 56.3 | 45 → 35 | 82 → 46 |
| Microphone | 42.7 → 41.8 | 64 → 109 | 64 → 212 |
| Snow Cone Cottage | 55.7 → 55.4 | 1,157 → 509 | 1,607 → 2,381 |

The microphone opened with 5,039 parent bricks. One startup check measured
476 ms to first submission and 2,426 ms to full refinement. All 15,276
fine bricks stayed resident on zoom in and out. Waiting for full refinement
before the Grab gave 41.3 previews/s and a 118 ms commit, so the extra
commit time persists once startup finishes.

On clay, two sequences of 48 additions followed by eight Grabs each gave
a median release time of 38.5 → 45.5 ms and p95 of 57.2 → 52.9 ms. Two
80-edit runs alternating groups of Add and Subtract gave median submission
times of 35.8 → 40.0 ms for Add and 35.6 → 40.2 ms for Subtract.

```sh
node scripts/sculpt_preview_bench.mjs --port 9222 \
  --url 'http://127.0.0.1:8080/?model=microphone' --size 40 --moves 90 --pull-percent 75
# Repeat with --wait-for-refinement to separate startup from the drag.
node scripts/sculpt_addition_bench.mjs --port 9222 --url http://127.0.0.1:8080/ \
  --modes grab,history --adds 48 --grabs 8 --history-edits 80
```

### Experimental geometric refinement

Try `?model=microphone&lod_error_px=0.15&lod_controls=1`. The number is a
tolerance in render pixels. Smaller values request finer detail. Omit it or
set it to zero for the default progressive fill. This experiment targets
streaming sculptures with one regional level. The optional extra finest
level uses the existing multi-level planner.

During the L1 bake, the GPU estimates trilinear interpolation error near
the surface from the sum of absolute second differences along the three
axes, divided by eight. It stores the maximum per brick in spare metadata
bits. The regular asynchronous bounds readback returns these estimates
with slot generations. Missing estimates fall back to ordinary refinement.
The planner projects the worst overlapping parent error at the near side
of each 4 × 4 × 4 group of L0 bricks. Groups below tolerance keep sampling
L1. Zooming closer can activate them without moving the clipmap. Zooming
back out preserves resident fine bricks. Recentring and edits reconsider
the affected coverage. Grab always refills its deformation footprint
before retiring the preview.

This estimates field interpolation error for a distance-like field. It
can miss features between parent samples and does not bound shading,
quantization or silhouette error. It changes how much of the existing
atlas is used. Atlas allocation and maximum resolution stay fixed.
With `perf=1`, the stream metric `geometricDeferred` counts deferred
regions including empty space, or reports −1 if the policy is disabled.

A paired 1280 × 720 headless Chrome WebGPU run measured time from the
start of the build through the last stream submission, in milliseconds.
The 170 × 190 central grille crop was pixel-identical in the two runs.

| Model | L0 bricks, default → 0.15 px | Settled, ms | First submission, ms |
| --- | ---: | ---: | ---: |
| Microphone | 15,276 → 13,899 | 2,482 → 2,106 | 509 → 512 |
| Clay Sphere | 9,020 → 0 | 869 → 151 | 46 → 46 |
| Snow Cone Cottage | 9,498 → 8,759 | 1,145 → 651 | 144 → 141 |

Grab results below are medians of three trials per setting, each with
90 moves, brush size 40 and 75% pull after startup settled. Handoff
includes the fine refill after the committed frame. The first Grab on
coarse clay has to materialize fine geometry under the brush.

| Model | Distinct previews/s, default → 0.15 px | Commit, ms | Handoff, ms |
| --- | ---: | ---: | ---: |
| Microphone | 41.9 → 43.1 | 97.6 → 98.7 | 187.1 → 207.8 |
| Clay Sphere | 56.4 → 56.4 | 42.5 → 49.8 | 54.3 → 83.2 |

Run the refinement smoke test above with `&lod_error_px=0.15` appended to
the URL. Repeat with `?scene=sculpt&perf=1&lod_error_px=0.15` for smooth
clay. The test allows a fully coarse initial view and checks that zooming
preserves or increases fine residency. The Grab and history commands above
accept the same parameter. Use `--wait-for-refinement` for preview timings.

### Grab cursor pre-refinement

With geometric refinement enabled, the editor uses the surface pick that
already positions the Grab ring. Holding the pointer within 20% of the
brush radius for 50 ms requests up to 48 nearby deferred regions. The
request includes mirrored brush centres and accounts for the wider support
of a long pull. It uses idle streaming capacity and preserves the atlas
reserve for edits. An incoming stroke can interrupt the batch. Pressing
immediately still captures the current surface without waiting for it.

The hover pass fills fine bricks on the current sculpture. The release
still has to bake the changed shape. A press without a preceding hover,
including a touch gesture, gets no advance work. Hovering can grow fine
residency as the pointer visits new areas. Set `lod_pregrab=0` to disable
the pass while keeping geometric refinement enabled.

```sh
node scripts/sculpt_preview_bench.mjs --port 9222 \
  --url 'http://127.0.0.1:8080/?scene=sculpt&lod_error_px=0.15' \
  --wait-for-refinement --hover-ms 250 --expect-pregrab \
  --moves 90 --size 40 --pull-percent 75
```

For the control, append `&lod_pregrab=0` and omit `--expect-pregrab`.
Repeat with `model=microphone` in place of `scene=sculpt`. The check
requires a single hover request, a positive increase in published L0
bricks before press, and no edit during hover. The trace separates
`hoverSamples` from the measured gesture.

Five paired trials per scene alternated which setting ran first in headless
Chrome WebGPU at 1280 × 720. Both settings used a 0.15 px tolerance and
the same 250 ms hover, 100 ms press pause, 90 moves and 75% pull. Values
are medians from CPU submission timestamps. Handoff runs from release to
the first frame that replaces the captured preview with the edited surface.

| Scene | New L0 bricks on hover | Previews/s, off → on | Release to commit, ms | Release to handoff, ms |
| --- | ---: | ---: | ---: | ---: |
| Clay Sphere | 312 | 55.8 → 55.7 | 54.2 → 41.9 | 88.6 → 69.4 |
| Microphone | 101 | 42.1 → 42.1 | 99.7 → 99.9 | 210.6 → 196.9 |

The median time from the first move to the first changed preview rose
from 8.9 to 19.0 ms on clay and 30.6 to 34.3 ms on the microphone. The
microphone handoff ranges overlapped substantially (197–234 ms off,
178–212 ms on). Treat its smaller gain as provisional. All ten enabled
trials finished the hover pass before the press.

### Optional LOD controls

Open the sculpt viewer with `?lod_controls=1` to expose **LOD streaming**
under **More settings (⋯)** and compare geometry detail on an existing sculpture.
**Baseline detail** adds a finer level (half the original level-0 sample spacing). **Extra finest level** adds another level
with half the resulting spacing, either always enabled or only while idle.
Outer windows retain the original coverage. The finest sample spacing applies
within its window. Use **Show LOD colors** (or `?debug=level`)
to inspect actual coverage across the sculpture.

Click **Apply LOD settings**. Changes to the stack rebuild the atlas from the
published revision, preserving the camera, edits and undo/redo history. Switching
between Always and Only when idle uses the same allocated stack and applies live.
The experiment reserves a 384³ atlas (subject to adapter limits). The panel
reports active level range, sample spacing, atlas occupancy and frame pacing.

**Baseline load distance** and **Extra load distance** independently control
when their added levels are needed, in world metres from the camera to the
surface under the centre of the view. A value of 0 permits any distance.
For Clay Sphere, try 2 m for the baseline and 0.8 m for the extra level.
A gated level starts unresolved if the view is too far away, and its resident
bricks are retired when zooming out. The stream avoids planning and baking
those levels, including edits made at a distance. Returning within range
streams them back in against the latest sculpture. If the baseline limit is
exceeded, the extra level also stays disabled. A 15% exit hysteresis prevents
repeated unloading near a threshold. Distance limits combine with the idle
mode and apply live. The allocated atlas is retained for reuse when zooming in.
The panel displays surface distance and resident bricks per level.

In idle mode the renderer uses the complete parent coverage during camera
motion, brush gestures and pending authored revisions. It holds admission of
new finest-level region refills and favours coarse-first local edits. When the
selected cooldown expires, the finest level resumes drawing and streaming;
remaining unresolved regions fall back to their parents until refined.

## URL parameters

Useful for sharing a view and for captures:

```
?scene=sculpt|sculpt_portrait|sculpt_rover|sculpt_snow_cone|cake_world|cake_world_mesh|three_uprights|mesh_csg|materials|large_world|fbm_world|csg|golden:menger|example:...   default: sculpt
&quality=540|720|900|1080                                     default: 720
&pose=hero_eye|hero_air|mid_air|far_eye|edge_out|cave         world camera pose
&debug=shaded|depth|normal|steps|hit|sdf|level|updates|shadow|bricks
&normals=atlas|field  normal reconstruction (default: atlas)
&shadows=0|1
&stream=0|1        disable/enable camera-following updates
&lod_controls=1    expose the experimental LOD settings in the sculpt menu
&lod_error_px=0.15  experimental geometric error tolerance in render pixels (default off)
&lod_pregrab=0|1   pre-refine deferred regions under Grab on hover (default 1 with lod_error_px)
&lod_bias=0|1      add one finer sculpt clipmap level (default 0)
&lod_extra=off|always|idle  optional additional finest sculpt level (default off)
&lod_bias_distance=0      baseline load distance in metres (0 = unlimited)
&lod_extra_distance=0     extra level load distance in metres (0 = unlimited)
&lod_idle_ms=150|400|1000   interaction cooldown for idle detail (default 400)
&autopilot=8       fly forward at N m/s (demo/profiling)
&stream_budget=512 override camera work units per step (normally 512, up to 2048 during sculpt refinement)
&perf_edit_cells=N override dirty cells one interactive edit may plan per step (default: 8192)
&perf=1            record browser performance samples and User Timing spans
&perf_pacing=0     disable the default between-frame stream step for comparison
&perf_batch_strokes=1  experiment with batching stamps during held world strokes
&perf_live_dabs=0  compare Sculpt Add and Subtract with direct per-dab publication
&perf_brush_region_priority=0  compare with ordinary fine-region ordering
&perf_camera_probe=1   sample near-view fine coverage with perf=1
&perf_camera_regions=1 compare Large World with only L0 streamed by region
&perf_incremental=0    replay full active lists during sculpt bakes for comparison
&perf_edit_worker=0    disable the default edit-planning worker for comparison
&perf_edit_workers=N   override the edit-planner pool size (default: Sculpt adapts to CPU count)
&perf_edit_priority=1 try publishing edits on resident coverage before camera moves
&perf_progressive=0 disable threshold-based coarse publication (the L0 hold is independent)
&perf_progressive_cells=N override the CSG fine-cell threshold for coarse-first Sculpt edits
&perf_progressive_deformation_cells=N override the deformation threshold outside a hold (default 512)
&sculpt_preview=adaptive use clipmap previews instead of the default GPU volume
&perf_deform_preview_throttle=0 disable dropping/coalescing deformation previews during a drag
&perf_hold_l0_until_release=0 refill L0 after each deformation preview instead of holding it until release
&perf_deform_preview_interval_ms=N spacing with unresolved coarse regions during a hold (default 400)
&perf_gpu=1        collect GPU trace-pass timestamps with perf=1 when supported
&perf_turn_scale=0 keep the selected resolution while turning, dragging a part or brushing
&perf_frame_queue=0 disable the WebGPU frame queue limit for comparison
&material=0|1|2|3|4|5    initial material: inherit, presets, or custom for new union edits
&perf_no_materials=1   drop explicit edit materials for A/B profiling
```

The browser uses baked atlas normals by default. The normal atlas adds 512 MiB
of GPU memory to worlds using a 512³ distance atlas. Set `normals=field` to use
the lower-memory field gradient. The viewer also uses field normals if the
device's buffer size limit is too low to initialize the atlas. Press **H** to
see the active normal source in the HUD.

## Materials

![Materials showcase: smooth-unioned metal and plastic, a hard-union sphere, and an explicit-material blend](../artifacts/web_materials.png)

Per-edit materials add albedo, metalness, and roughness. The Material picker
above applies to new **union / smooth-union** edits; subtract edits ignore it.
The Color, Metal, and Roughness controls edit the selected material. Moving one
of them while a preset or Inherit is selected forks those values into a Custom
material and switches the picker to Custom, so arbitrary colors and
metalness/roughness values are available without editing the built-in presets.
An explicit material fades into the base paint/clay with the same weight as the
geometric smooth union, and two explicit materials blend into each other.
`?scene=materials` is a static showcase. The material atlas is allocated lazily
when the first materialized revision arrives.

The trace uses a metallic-roughness model: direct sun GGX specular with the
existing shadow visibility, plus a procedural sky/studio environment reflection.
There are no screen-space reflections or GI, and transparent materials are not
rendered yet. Sculpt's inherited base material has 50% roughness and uses this
shading even before explicit materials are added. Other scenes without explicit
materials keep the legacy shading path.
The material atlas uses two RGBA8 3D textures. The regular clipmap bakes 4³
material samples per brick, using 128 MiB with a 512³ distance atlas or 54 MiB
with the browser showcase's 384³ atlas. Sculpt's baked comparison mode uses
the geometry's 8³ sample positions per brick. The three sculpt examples use a
256³ atlas (128 MiB for baked materials), and Clay Sphere uses a 320³ atlas
to leave more slots for edits and undo. The material textures are allocated
when a baked scene or edit first supplies explicit materials. The HUD reports
the material-atlas size.

## Sculpt

![Sculpt workspace with the custom material editor and a custom metal stroke](../artifacts/sculpt_material_editor.png)

Direct scene and saved project links skip the opening dialog. For the clay
workspace, use `?scene=sculpt` (aliases `clay`, `zbrush`). The
scene starts as one large matte clay sphere with a streaming clipmap focused
on the visible surface, a mint studio sweep instead of the daylight sky,
and a floating brush dock. Use **My sculptures → Examples** in the top-left project menu to open an editable copy of a starting sculpture.

| Scene | Direct link |
| --- | --- |
| Clay Sphere | `?scene=sculpt` |
| Terracotta Portrait | `?scene=sculpt_portrait` |
| Pip the Rover | `?scene=sculpt_rover` |
| Snow Cone Cottage | `?scene=sculpt_snow_cone` |

### Local projects

![My sculptures showing the four starting models](../artifacts/sculpt_gallery.png)

Select the project name at the top left to rename, duplicate, import or export.
**New sculpture** creates a fresh clay sphere. **My sculptures → Recent** lists
local projects by last save. Each card's **⋯** menu includes Delete, which asks
for confirmation. The four originals under **Examples** stay unchanged.

The workspace autosaves silently after an edit settles. If saving fails, use
**Export .sdfworld** to keep a copy. Reloading a saved project's URL reopens it in the same
browser profile and origin. A plain scene URL always starts fresh. Clearing
site data removes the library. Use **Export .sdfworld** to keep a backup or
move to another browser. **Import file** creates an independent project. No
project data is sent to a server.

In **⋯ → More settings → Scene background**, choose a swatch or a custom color.
**Reset** restores the starting model's backdrop. The background affects the
viewport and gallery preview while preserving material reflections and lighting.

A save includes the ordered dabs, palette, committed Grab fields, camera,
symmetry settings and backdrop. Reopening starts a new undo history.
The browser stores metadata and thumbnails separately from geometry in
IndexedDB and commits both in one transaction. Revision checks reject stale
writes from other tabs. If a save fails, export the current work before leaving.

The v1 file contains `SDFWORLD`, a little-endian 32-bit JSON header length,
a UTF-8 header, then a Rust word stream, optionally gzip-compressed.
Preset projects use `SDF1`. [Shape studio](shape-studio.md) projects use
`SDF2`, which embeds a byte count and word-padded UTF-8 shape program
before the scene index, palette and sculpt edits. The program regenerates
the base in the viewer and its edit workers.
The scene ID selects a versioned starting model. Keep the v1 builders compatible
when updating examples. The decoder limits the uncompressed payload to 256 MiB
and the brush suffix to 4,096 dabs. The [project store](../web/project_store.js)
owns storage and file I/O. The [portable codec](../crates/sdf-core/src/sculpt_document.rs)
reconstructs the ordered list without GPU caches.

### Brush controls

Sculpt evaluates the published CSG material at each surface hit. Hard unions
select one material and smooth unions blend materials with the CSG blend
weight. Geometry comes from the streaming clipmap. Hit-point evaluation adds
shading work as the number of colored edits grows. Append
`&sculpt_material=baked` to compare with the baked material atlas.

| Input | Action |
|---|---|
| Drag on the sculpture | Sculpt with the current Add/Subtract or deformation brush |
| Shift+left-drag, or drag off the sculpture | Orbit |
| Right-drag or middle-drag (desktop) | Pan |
| W/A/S/D or arrows | Move |
| Q / E | Move down / up |
| Shift / Ctrl | 4× / 0.25× move speed |
| Wheel | Zoom |
| Alt (hold) | Temporarily invert Add ↔ Subtract |
| Add / Subtract | Choose a sphere-dab brush that adds or removes clay |
| Grab | Drag to move existing surface and material |
| Material select | Material for new **+ Add** dabs: Inherit surface · Brushed metal · Polished metal · Copper · Matte plastic · Custom |
| Color / Metal / Rough | Edit the active material's albedo, metalness, and roughness; changes fork the preset/inherit values into Custom |
| Size slider / `[` `]` | Brush radius, 5–80 cm (for Grab the readout shows the effective radius; the authored examples scale it) |
| Strength slider | Control Add/Subtract dab depth or Grab displacement, 10–100% |
| Smooth slider | Blend width as a percentage of the radius |
| Symmetry / `M` | Enable or disable mirrored sculpting |
| X / Y / Z (Symmetry) | Select one or more reflection planes |
| Plane offsets | Move planes in world metres, reset to the scene origin, show or hide guides |
| `X` | Swap Add ↔ Subtract |
| Undo / `Z` | Undo the last edit (one dab, or one deformation gesture) |
| Redo / `Shift+Z` | Reapply the last undone edit |
| `R` / `G` | Reset camera / frame the sculpture |
| `H` | Show or hide the sculpt controls |
| `V` | Cycle renderer debug views |
| `1`–`9` (or numpad) | Brush size presets |
| `Esc` | Close the controls reference when open |

The Add, Subtract, and Grab tool buttons share the bottom dock. Brush settings,
Material, and the symmetry icon open separate popouts, with Output, camera
controls and fullscreen under More settings (⋯). The question-mark button beside
Undo and Redo opens the complete controls reference for the current layout. On touch devices, the
settings icons sit above the tool dock, and dragging the Brush icon adjusts
size directly. A press that starts on empty canvas becomes an orbit drag, so a stroke that
misses the sculpture never starts halfway through a rotation. Add and Subtract
use the same sphere shapes as the world viewer. In unpainted scenes the first
dab appears on press. The editor follows the pointer path at intervals of a
quarter of the projected brush radius (at least two CSS pixels), including
coalesced events and the final pointer-up segment. Holding still paints one
round dab. The GPU previews these operations locally and the stream receives a
single ordered revision on release. Explicit materials, unsupported captures
and `?perf_live_dabs=0` use the direct path, which samples at most 30 times
per second and waits for room in the world update queue. Each drag
snapshots the surface at press and raycasts all of that drag's dabs against the
snapshot, so the drag rides the surface it started on instead of climbing the
bulge it is building. The ring follows that same surface until release. A new
press starts from the latest scene, including the finished drag. The dabs still
smooth-union into the evolving field. At 0 % smoothness a dab uses hard union
or subtraction. Otherwise it passes
`k = radius × smoothness` to the smooth op, as in the other editable scenes.
Each dab is appended as its own sphere edit, so a drag that places several dabs
undoes one dab at a time; Redo is cleared by the next new dab. The Material
select and Color / Metal / Rough controls follow the
same material editor as the world viewer; the selected material applies to
additive dabs, so a metal or plastic dab smooth-unions into the sculpture,
while subtract dabs carve the material already there. Editing any material
value while a preset or Inherit surface is selected forks it into the Custom
entry. The Material button's swatch previews the selected material.

Terracotta Portrait, Pip the Rover, and Snow Cone Cottage are assembled from
material-bearing parts. With **Inherit surface**, each Add dab takes the dominant
material at its picked surface on the stroke's press snapshot. The dab retains
that material as it grows and blends into adjoining parts.

The workspace fills the viewport at its actual aspect ratio.

For editable models the [sculpt target](model-editor.md#where-strokes-live) selects World or a named part. The brush behavior and performance measurements below refer to World unless stated otherwise. A part target uses its local axes and origin for symmetry. Its live preview recomposes the model in a sampled region across linked copies. With `?perf=1`, the `local-sculpt` span records CPU time to prepare a preview or accept a release, the gesture edit count, and the sampled grid side for held updates. GPU presentation, publication and fine refill happen separately.

For stationary model edits, `stream.recenterMs` includes the incremental scan of retained samples. Its 4 ms budget is checked periodically and excludes the final transaction setup. A `model-refine` span records submission of a release preview slab. Its `ready` flag marks the final copy into the visible tile. The time in the span measures CPU submission. Use the [bake pacing test](model-editor.md#regression-check) to check browser frame gaps through publication and fine refill.

The ring cursor shows the projected brush radius at the surface under the
pointer, dims off the sculpture, and turns warm when the brush is subtracting.
On touch devices, one finger follows the same sculpt-or-orbit rule, while two
fingers orbit and pinch-zoom around the sculpture and three fingers pan. The shelf's Undo and Redo
buttons mirror `Z` and `Shift+Z`.

The sculpt workspace opens facing along the negative Z axis, centered on the
X reflection plane. **Symmetry** starts disabled with X selected. X reflects across the YZ plane
through the configured X coordinate, and Y and Z work the same way. Select
any combination for up to eight brush locations. The colored guides show the
world-space planes, and dashed rings show reflected brush locations even on
the far side of the sculpture. The mobile Symmetry foldout offers the same
settings. Plane offsets are in metres, with zero at the authored scene origin.
Changing the scene resets the symmetry settings; changing output resolution
preserves them.

The symmetry selection is captured at the start of each gesture. Add and
Subtract fold the brush domain with absolute coordinates, so all reflected
spheres form one SDF operand and one undoable dab. Smooth blending is applied
once over the combined brush field, with no additional build-up on a plane.
Grab reflects both the support and the displacement direction in one
simultaneous map, with bounded overlap strength. Existing geometry and
materials are sampled at each reflected location, including asymmetric
sculptures. A mirrored Grab remains one undoable gesture.

**Grab** moves the surface that already exists. A drag snapshots the picked
point, normal, and a screen-facing plane at press, then derives every sample
from that snapshot. Grab follows the pointer in the fixed plane: at full
Strength it pulls the picked point by up to one brush radius, and a longer drag
widens the warp support instead of pulling farther. A click or a drag shorter
than half a pixel is a no-op. The **Strength** slider (10–100%) scales Grab. The
three authored examples are built at 16× scene scale; their deformation lattice
is 8× coarser and the effective deformation brush radius is scaled 8× (the Size
readout shows the effective radius while Grab is selected). The deformation
moves the geometry and its authored materials together and stays inside the
brush's support. A later Add/Subtract dab starts
in world space and is not retroactively moved; the next deformation moves every
existing operand, including those dabs. Each Grab press-drag-release is one undo
step, and Undo/Redo restore the exact field snapshot, including after a
consolidation. While Grab is selected, the shelf hides Material, Color, Metal,
Rough, and Smooth because they only apply to dab brushes. The
implementation keeps lattice composition in Wasm. Proof-seeded local edits in
deformed scenes can use the browser edit-worker pool, which now carries the
sparse deformation fields and recent maps; revisions that change a deformation
map still seed geometric edit boxes and remain on the serial path. A
foreground preview plans up to a larger edit cell budget while the edit
deadline bounds CPU time, so typical brush previews publish without waiting for
several camera-streaming steps. Very large brushes on heavy authored scenes
still rebake many bricks; coarse-first publication now shows their coarse
shape first and fills the fine detail afterward. During deformation gestures,
that fine L0 refill is held until release by default.
Each completed deformation folds its remaining recent maps into the sampled
displacement lattice, which keeps the next cursor raycast's marching bound
small. Smooth additions placed over a deformation use the exact per-brick
sample extrema that the GPU bake writes for quantisation: the renderer maps
them back asynchronously for deformed scenes, and the append proof uses them
for the stored-sample sign and value tests while occupancy and static-page
proofs retain conservative field bounds. Before field-carrying workers, this
cut the 18-Grab centre probe from 237.9 ms to 99.6 ms at the default 2 ms edit
slice. Workers now carry fields: repeated final runs measured the same centre
probe at 25.7–27.3 ms (off-centre 5.6–6.8 ms) against an 18.75–19.0 ms worker
baseline, while workers-disabled runs measured 71.6–99.6 ms. The worker threshold
starts at 512 direct target cells. After 64 Sculpt edits it falls with the
length of the history, reaching 64 cells at 512 edits. Small brushes can
then use workers as the cost of checking each cell grows. The addition
benchmark below reproduces both paths.

![Grab selected after a deformation sequence that moved the copper material on Clay Sphere](../artifacts/sculpt_deform_clay.png)

Sculpt reuses the unquantized GPU results of previous Add and Subtract
operations. Each cached brick stores f32 distances for its 8³ interior and
six normal-stencil faces. Baked material mode also retains the unencoded
material blend and distance at each material sample. The usual quantization
and normal generation run after applying new operands. With default hit
materials, the cache uses 14.16 MiB of GPU storage for 4,096 bricks before
Grab. Once a sampled deformation is present, atlas normals can require up to
four layers on each face. The cache then holds 2,441 bricks, including the
unrounded normal stencil radius at each interior sample. The GPU buffer is
capped at 24 MiB across all modes, with fewer slots for baked materials.
Wasm also tracks the ordered active edit IDs for each cached brick.

Reuse requires matching level, grid origin, cell and ordered edit prefix.
Changing an existing Grab field, changing the maximum deformation spacing
or undoing an edit invalidates the cache. Evicted bricks and bricks that
gain a mapped operand replay their complete active lists. Subsequent Add
and Subtract dabs can only narrow the normal stencil, so they can reuse
the deformed samples at the original grid resolution. Undo and redo retain
the original individual dab history.
With `perf=1`, stream samples report the numbers of edit references sent
to the shader (`bakeRefs`) and skipped through reuse (`reusedRefs`).

Sculpt publishes expensive Add and Subtract edits coarse-first. The more
edits a brick has to revisit, the sooner this helps. The fine-cell threshold
starts at 32,768 and falls to 4,096 after 64 edits, with a floor of 3,072
(262,144 divided by the edit count, clamped to 3,072–32,768). This keeps
a 25 cm brush on Clay Sphere at full resolution. Use
`perf_progressive_cells=N` to hold it fixed. When the camera is settled,
the edit reaches the threshold and L1 also needs an update, the transaction
publishes the fallback levels while marking the affected L0 cells unresolved.
The tracer shows the new edit through L1 at once, and the ordinary region
scheduler refills L0 while you keep sculpting. Time to first visible feedback
drops; full-resolution convergence can take longer than an atomic rebake,
especially when a long drag leaves fine regions across the swept path.
Grab uses a [GPU volume preview](#measuring-grab-previews) by default,
including all symmetry combinations. Each reflected drag disk captures its
actual local field in a reusable 96³ tile of the shared GPU texture atlas.
Overlapping tiles are blended during tracing. The atlas grows from 6.75 MiB
for one capture to 54 MiB for eight; its largest allocation is reused until
the renderer is rebuilt. The final warp stays visible through coarse publication
until the affected L0 cells refill. Atomic commits and deliberately suspended
L0 levels hand off at publication. The drag queues no preview revisions.
The symmetry masks and offsets also travel with worker edit requests and
the authored deformation field.

The following planning and refill controls apply to adaptive clipmap previews.

During an adaptive Grab, the viewer holds the finest level (L0) until release whenever
the camera is settled and a coarse fallback is updating. This skips fine
planning even where an earlier preview already left the cells unresolved.
While the renderer is busy, the gesture retains its latest target. The
400 ms preview interval only applies if a coarser level also has unresolved
regions during the hold. Release bypasses preview throttling, commits the
final target and resumes L0 refill. Outside the hold, deformation-only
revisions use a 512-cell threshold for coarse-first publication.

The foreground planner can spend 2–8 ms on an active Grab preview or a
held Add/Subtract stroke. This lets a small dab finish in the same frame as
its pick. It allows less time when other work has already used part of the 10 ms
callback target. An overrun reduces the following slice, which then recovers
by up to 1 ms per callback. The frame timer aims for a 60 Hz cadence by
subtracting callback time from the target period and waiting 8–16 ms.
When the GPU queue fills, the viewer skips enqueueing another preview and
backs off. It shortens the delay gradually after successful presentations.
The timer also adapts while a captured Grab commits and its fine cells refill,
and while an idle sculpture refines after 100 ms without input. The captured
commit gets the same 2–8 ms planning allowance. Unrelated edits retain the
2 ms slice. The ordinary 16 ms delay resumes when this work settles.

Use `perf_hold_l0_until_release=0` to allow refill during a drag. Combine it
with `perf_progressive=0` for atomic publication. The two threshold overrides
are `perf_progressive_cells` and `perf_progressive_deformation_cells`.
`perf_deform_preview_throttle=0` allows one queued preview while another
is pending. The GPU queue limit still applies.

### Measuring Grab previews

Open `?scene=example:sculpt_portrait`, select **Grab** and drag the nose.
The GPU volume preview is on by default. Append `&sculpt_preview=adaptive`
to compare the clipmap preview. Both paths use the same deformation history
and release bake.

The volume path captures the published sculpture around the pick on pointer
down. It reuses a 96³ RGBA16Float texture (6.75 MiB) and skips field
evaluation outside the brush's reach. Each move updates the inverse warp
without queueing a scene revision. Release queues one edit and the renderer
reuses the captured field inside the brush until the committed fine detail
is ready. The preview approximates the final surface, so a small change at
handoff is still possible. A later edit supersedes the capture. A new Grab
can reuse the atlas as soon as its source revision publishes, even during
refill. A non-symmetric gesture may use the adaptive preview while an earlier
edit is queued. A mirrored GPU gesture waits for its source revision to
publish before capturing its regions. Leave `sculpt_material=baked` off when testing it. See the
[browser comparison](sculpt-deformation-plan.md#gpu-volume-preview) for
the cost of capture and the change in preview cadence.

Run the following against a served viewer and a separate Chrome profile with
remote debugging enabled. The benchmark enables `perf=1` automatically.

```sh
node scripts/sculpt_preview_bench.mjs --port 9222 \
  --url 'http://127.0.0.1:8080/?scene=example:sculpt_portrait&perf_gpu=1' \
  --size 40 --pull-percent 75 --prior 6 --out /tmp/portrait.json
node scripts/sculpt_preview_bench.mjs --read /tmp/portrait.json
# Mirror across all three planes, still using the GPU volume preview.
node scripts/sculpt_preview_bench.mjs --port 9222 \
  --url 'http://127.0.0.1:8080/?scene=example:sculpt_portrait&perf_gpu=1' \
  --size 25 --symmetry XYZ --out /tmp/portrait-mirror.json
node scripts/sculpt_preview_bench.mjs --port 9222 \
  --url 'http://127.0.0.1:8080/?scene=example:sculpt_portrait&perf_gpu=1&sculpt_preview=adaptive' \
  --size 40 --pull-percent 75 --prior 6 --out /tmp/portrait-adaptive.json
```

The benchmark sends 120 pointer moves along a 270° arc at a target interval
of 17 ms. `updatesHz` counts distinct previews in submitted frames from the
first motion until release. The adaptive path tracks scene revisions and
the volume path tracks warp updates. `gapP95Ms` measures gaps between those
updates. Compare with `submittedFramesHz`, which also counts frames showing
unchanged geometry. `inputDeliveryP95Ms` covers the event timestamp through
delivery to a capture listener. These measurements stop short of display
latency. The benchmark rejects a volume run that falls back to adaptive
previews, loses the last warp before the affected cells refill, or keeps the
volume active after they are ready. `refillFrames` counts submitted frames
of the committed revision still showing the preview. `handoffMs` measures
release to the first submission using the committed surface alone.
For mirrored Grabs the benchmark also checks the expected capture count.
`persistentMiB` is the renderer's tracked allocation size at capture, and
`settledAfterReleaseMs` includes the fine-region refill after the committed
revision appears.

To check the first movement, add `--press-ms 0 --gpu-done --moves 40`.
This drops the usual 100 ms pause before the arc and requests a WebGPU
queue completion callback for each submitted frame. `timeToFirstGpuDoneMs`
starts at the first pointer move and ends at the callback for the first
changed frame. `submitToGpuDoneP95Ms` measures submission to callback for
changed frames. Both include queueing and callback scheduling. Run the
ordinary cadence test separately to avoid extra callback overhead.

#### Symmetry measurements

On 2026-12-20, headless Chrome with WebGPU on an Apple M4 Pro at
1280 × 720 ran one 70-move
Grab arc per mode from the then-default oblique camera view, with the size slider at 25 and the usual 100 ms press
pause. The Clay Sphere history benchmark used 40 alternating-group
Add/Subtract dabs at size 25 with edit workers enabled.

| Workload | Off | X | XYZ |
|---|---:|---:|---:|
| Clay Sphere Grab (submitted previews/s) | 54.7 | 57.1 | 56.2 |
| Terracotta Portrait Grab (submitted previews/s) | 54.5 | 56.1 | 55.5 |
| Clay Sphere CSG (median input-to-submit, ms) | 35.9 | 36.3 | 37.9 |

Every axis combination submitted live GPU previews and one commit per Grab.
The Portrait XYZ arc submitted the authored revision 455 ms after release
and completed fine-region refill at 1.17 s. A separate immediate-move run
with GPU completion callbacks measured 25.5 ms to the first changed frame's
completion with symmetry off and 84.1 ms with XYZ enabled. Steady motion
cadence in that run was approximately 50 submitted previews/s with XYZ.
Tracked GPU allocation at Portrait capture was 124.68 MiB off and 171.93 MiB
with XYZ, an increase of 47.25 MiB for seven extra tiles.

Reproduce the CSG workload with

```sh
node scripts/sculpt_addition_bench.mjs --port 9222 \
  --url http://127.0.0.1:8080/ --modes history --history-edits 40 --size 25 \
  --symmetry XYZ --out /tmp/scene-mirror-csg.json
```

## Three Uprights

Open `?scene=three_uprights` and click **Start** to walk in the courtyard.
Use **L** or the **Landing** picker to switch between the courtyard, wall
landing, and upper gallery. Each landing sets the direction of gravity and
turns the camera to match. The courtyard and wall landing share a staircase.
**C** toggles flight, and **R** returns to the courtyard. Falling out of the
atrium while walking returns you to the current landing.

Use `&pose=courtyard`, `&pose=wall`, or `&pose=gallery` to open a specific landing.

## Mesh CSG

Open `?scene=mesh_csg` or choose **Mesh CSG** in the scene picker. The teal
shell on the left is a closed mesh with a sealed cavity. The amber block on
the right has a groove cut by a second placement of the same mesh. The groove
surrounds an island that the cutter's cavity leaves in the block.

Click **Start**, then press **Esc** to release the pointer and **H** to show
the controls. Select **Cut sphere** with a radius of about **0.65 m** and
click the front face of the teal shell to open the cavity. Press **Z** to undo.
Use **C** to switch to flight if needed, then scroll away from the scene or
hold **S** to move back. Press **V** until the HUD shows **Clipmap level**.
Press **R** to return to the opening view with the edit still in place.

For repeatable views, open `?scene=mesh_csg&pose=near&debug=level`, then replace
`near` with `lod1`, `lod2`, `lod3`, or `lod4`. These URLs load a fresh scene.
The five world clipmap levels range from about 2.2 cm to 35.7 cm between
samples. The mesh asset uses one 33³ grid at 12.5 cm spacing. Each world level
resamples that grid when baking the CSG result. In a 720p Chrome run, both
cuts remained legible at L2. The rim rounded at L3 and the groove lost
definition at L4. Returning to the starting pose recovered the close view
with the brush cut intact.

The included triangle mesh has an oppositely wound inner surface. To
regenerate the 35,937-byte asset from the OBJ, run this from the repository root.

```sh
c++ -O2 -std=c++20 scripts/bake_mesh_csg.cpp -o /tmp/bake_mesh_csg
/tmp/bake_mesh_csg
```

### Fixed-fine mesh in Cake World

Open `?scene=cake_world_mesh` or choose **Cake World (Mesh)** in the scene
picker. The teal housing beside the front stepping stones is an editable
solid. Select **Cut sphere** with a radius of around **0.55 m** and click
its front wall to open it.

The housing enters Cake World's edit list as a union and uses one 6.25 cm
sparse asset grid. The six-level world clipmap samples that grid when baking
each level, with world spacing from 3.6 cm near the camera to 1.14 m in the
outer level. Scroll back in flight to see the housing's detail change and
press **R** to return with the edit intact. Add `&debug=level&pose=lod1`,
`lod2`, or `lod3` for bookmarked coarse views of a fresh scene.

### Thin-wall and sparse-asset comparison

These scenes share the same triangulated housing, block, camera route, and five
world clipmap levels. The source front wall varies from roughly 8 to 14 cm.

| Scene | Asset samples | World bake |
| --- | --- | --- |
| `mesh_thin_dense` | 33³ at 12.5 cm | Fixed asset grid |
| `mesh_thin_coarse` | 17³ at 25 cm | Fixed asset grid |
| `mesh_thin_sparse_ab` | 33³ and 17³ | Select an asset level from the world voxel spacing |
| `mesh_thin_sparse` | 65³, 33³, and 17³ | Select an asset level from the world voxel spacing |
| `mesh_thin_sparse_fine` | 65³ at 6.25 cm | Hold the finest asset level fixed |

The automatic modes pick the coarsest asset grid whose cells are at most as
wide as the world voxels, defaulting to the finest grid. CPU picking uses the
finest grid for the scene. The planner encloses all selectable asset levels
before it discards a brick or reuses one across an edit.

The sparse file loads as a unit. Each level has a directory of 4³-cell tiles.
Entries represent saturated interior, saturated exterior, or a page of 5³
samples. Adjacent pages share sample planes, and identical pages share a
directory target. The two coarser levels take 31,918 bytes as a standalone
file, compared with 40,850 bytes for their dense grids. The full three-level
file takes 91,614 bytes, compared with 315,475 dense bytes.

In Chrome at 720p, the matched dense and sparse scenes produced pixel-identical
near views before and after the sphere cut. The 25 cm grid lost much of the
housing even in the near clipmap. Starting at 6.25 cm restored the wall, and
the mesh cutter left a continuous groove. At L3 the wall developed gaps.
At L4 it mostly disappeared even with the asset held at 6.25 cm, where the
world spacing was 35.7 cm. All four routes restored the edited close view on
return and accepted undo. A separate smooth cut and undo both reached canvas
submission.

These are medians of three runs per mode on the same local Chrome WebGPU
session. Each run used one 0.55 m hard cut followed by zoom stops at 8, 15, 29,
and 56 m along the camera's Z axis. Build covers the viewer's scene build.
Stamp and frame-gap values end at canvas submission. All 27 near-view probes
recovered fine coverage within 98 ms of the first frame at each zoom stop.

| Mode | Build | Stamp to submit | Present gap p95 | Renderer allocation |
| --- | ---: | ---: | ---: | ---: |
| Dense 33³ | 50.4 ms | 38.5 ms | 19.6 ms | 88.0 MiB |
| Sparse starting at 33³ | 46.5 ms | 34.1 ms | 19.4 ms | 87.9 MiB |
| Sparse starting at 65³ | 58.6 ms | 60.1 ms | 19.6 ms | 118.9 MiB |
| Sparse fixed at 65³ | 68.4 ms | 32.9 ms | 19.7 ms | 118.8 MiB |

The 65³ modes use a 256³ atlas to leave room for close-up edits. The other
modes use a 224³ atlas. The auto 65³ scene reached 24,440 slots during a
separate test with cuts just inside and just outside the block.

To reproduce the dense grids and pack the sparse fixture from its OBJ:

```sh
c++ -O2 -std=c++20 scripts/bake_mesh_csg.cpp -o /tmp/bake_mesh_csg
mesh_fixture_dir=crates/sdf-core/src/examples/mesh_csg
for side in 17 33; do
  /tmp/bake_mesh_csg "$mesh_fixture_dir/thin_housing.obj" "$mesh_fixture_dir/thin_housing_$side.sdf8" "$side"
done
/tmp/bake_mesh_csg "$mesh_fixture_dir/thin_housing.obj" /tmp/thin_housing_65.sdf8 65
python3 scripts/pack_mesh_lods.py "$mesh_fixture_dir/thin_housing.sdfb" \
  65:/tmp/thin_housing_65.sdf8 \
  "33:$mesh_fixture_dir/thin_housing_33.sdf8" \
  "17:$mesh_fixture_dir/thin_housing_17.sdf8"
```

The offline OBJ baker accepts triangulated position indices with optional
texture and normal indices. It checks triangle degeneracy and oriented edge
pairing. The asset must fit with room for its saturated exterior in the 4 m
cube.

## What it renders

- **Worlds**: the generated 2 km and 500 m worlds use a camera-following
  streaming clipmap with ring-region coverage. The 2 km world runs nine levels
  on a 512³ R8 atlas.
- **Compact scenes**: most presets, golden scenes, and examples use a fitted static
  clipmap on a 384³ atlas. These are a few thousand bricks and build in tens of
  milliseconds.

## Cut pipe

**K** turns on a moving capsule-shaped cut. Walk or fly through it with
**WASD**. The cutter follows the camera's aim up and down in both modes.
In walking mode, aim steeply down to fall into the cut. The opening closes
when you press **K** again.

## Live click editing

Streaming world scenes support the same click-to-edit loop as the native viewer:
pick a mode (hard add/cut or a smooth union/subtract), set the brush radius and
smoothness, click or hold on a surface to stamp, and undo it. Edits go through the ordered
`EditSession`, freeze a revision, and publish through the clipmap stream, so they
bake only the bricks the edit can touch.

![Smooth union stamp with the edit-mode panel](../artifacts/web_edit.png)

**Sphere picking is CPU-side.** The native viewer reads the hit distance back from the
G-buffer, but a WebGPU buffer map needs an async round trip; in headless Chrome
the map callback arrived seconds after the click. Instead, the shell
sphere-traces the *authored* field with `Node::eval` for one ray (0–15 ms for the
2 km world's 1,503 edits; 0–6 ms once warm). That is also exactly the field an edit is applied to,
so picking cannot disagree with the bake.

**Publication** waits for the whole revision. The planner may visit thousands
of candidate cells for a stamp that bakes hundreds of bricks. Brush radius,
blend width, and the scene under the brush affect the work. The stream queues
up to 16 revisions to keep rapid clicks in order. If the queue is full, the
shell rolls back the latest authored edit and reports the rejection.

**Rebuilds keep the geometry.** Changing the output resolution rebuilds the
clipmap from the session's composed list, so edits stay on screen. That folds
the authored suffix into the new base: undo history does not span a rebuild, and
the HUD shows `N edits (M baked)` for the carried-over work. Compact preset
scenes are static builds and have no live edit path (the brush reports that
instead of silently doing nothing).

## Profiling clicks and LOD streaming

Add `?perf=1` (or `&perf=1`) and start the viewer. In Chrome DevTools,
record a Performance trace while clicking or moving. The Timings track includes
`sdf.frame`, `sdf.pick`, `sdf.stream`, `sdf.render-submit` and
`sdf.present-submit`. For an accepted press, `sdf.edit-to-submit` spans the
pointer event through submission of the first canvas frame carrying that
revision. `sdf.stamp-to-submit` measures each stamp separately, including
any time it spends waiting for its batch. Render,
bake and present timings are host-side API timings. The end of canvas
submission does not measure GPU completion or display scanout.

The console retains the latest 4,096 samples with durations and counters.
Clear the capture after loading and before reproducing the issue:

```js
window.__sdfPerf.clear()
// Click the brush or fly, then read the capture.
const samples = window.__sdfPerf.snapshot()
console.table(samples.filter(s => s.kind === 'edit-to-submit'))
console.table(samples.filter(s => s.kind === 'stream' && (s.pending || s.published)))
```

- `timerGapMs` is the wall time from the end of one callback to the start
  of the next. `timerDelayMs` records the delay requested for that callback.
- `render-submit` records a new GPU trace. `render-reuse` means a shaded
  sculpt frame used the existing color texture. Both can lead to
  `present-submit`, so count trace passes separately from canvas submissions.
- Stream samples break out admission/recenter, corpus preparation, planning,
  bake submission, detail and publication. Compare `planMs`,
  `planDeadlineReached`, `planCellsResolved` and `workBudget` while
  `pending` stays positive. Camera work can spend its budget on occupancy
  checks that resolve no cells, so resolved cells can be below the check limit.
- Use `queuedRevisions`, `activeEdit` and `publishedEdit` to distinguish time
  waiting for an edit to start from time spent planning it. For camera
  streaming, compare `cameraPending`, `requestedFocusLagM` and publications.
  `classifierObservedMs` reports submission-to-readback observation when the
  classifier is active. The default browser path uses CPU planning.
- A pure foreground edit may plan more cells in one step than camera streaming:
  `perf_edit_cells` (default 8192) caps its dirty cells, while the edit
  deadline still limits CPU time. Navigation and between-frame steps normally
  get 512 work units. Stationary sculpt refinement can use up to 2048 units
  and a 2–8 ms adaptive deadline. Lower `perf_edit_cells` to compare with
  the old, more gradually published edit pacing.
- `cursor-pick` measures the brush ring and `pick` measures a dab. For both,
  `traceMs` is the CPU pick time, `hit` reports a surface hit, and `reused`
  indicates that the same ray and sculpt snapshot already had a result.
  Filter to `reused === 0` to measure fresh rays. The ring also reports the
  global marching bound in `lipschitz`. Watch these alongside the browser's
  long-task timeline after adding many deforming strokes. Committed strokes
  consolidate their remaining recent maps so the bound stays near the sampled
  lattice value.
- `sampleBounds` in stream samples counts resident bricks with exact GPU
  sample extrema loaded for the stored-sample proof. The table is seeded when
  a deformation field first appears and filled by edit/camera readbacks while
  a field is present; undeformed scenes do not perform these readbacks. Stale
  slots are filtered by a per-slot generation before bounds are installed.

With `perf=1`, explicit `perf_tick_ms` and `perf_edit_ms` values independently
pin the timer and planning slice, including during Grab. Use
`perf_tick_ms=16&perf_edit_ms=2` to disable both adaptations.
Other controls include `perf_camera_ms` (normally 4 during navigation),
`perf_edit_cells` (default 8192), or `stream_budget` (camera work limit).
Keep scene, pose and output resolution fixed.
The edit and camera deadlines are cooperative and can be exceeded by work
that runs between deadline checks. For headless capture, pass `--perf-out
/tmp/sdf-perf.json` to the smoke script and add `perf=1` to its URL.

### Between-frame streaming

The viewer gives an admitted transaction one extra planning and bake
step between canvas submissions when the timer leaves room. It caps the
additional step at 512 planner work units and uses a cooperative planning
deadline of up to 4 ms. A WebGPU readback marker gates the next optional
bake. Transaction admission and publication still run in the frame callback.
Look for `sdf.background-task`, `sdf.background-skip`, and the
`betweenFrames` field in stream samples. Use `perf_pacing=0` for the
frame-only control.

Matched headless Chrome 158 captures used the 2 km world at 720p, the
`hero_eye` starting pose, and the 16 ms render timer.

| Measurement | Frame callbacks only | With between-frame streaming |
|---|---:|---:|
| 1.20 m smooth subtract, default settings, one pair | 567 ms | 247 ms |
| Same edit with 8 ms and 2,048 work units, median of three runs | 168 ms | 134 ms |
| 8 m/s flight, p95 requested-to-published focus lag, two runs | 7.7–8.2 m | 3.9–4.0 m |
| Same flights, p95 frame callback interval | 23.6–24.1 ms | 23.0–23.6 ms |

Edit latency ends at canvas submission. Each test flight compares its first
three seconds of streaming. Extra callbacks reached 9.8 ms despite the 4 ms
planning cap because the deadline is checked cooperatively and excludes
bake submission. The default single-stamp pair had a longest main frame
callback of 20 ms for the control and 27 ms with the experiment.
After enabling between-frame streaming by default, a fresh paired capture
measured 639 ms with `perf_pacing=0` and 242 ms using the default.

### Held-stroke batching experiment

With `perf_batch_strokes=1`, the first press queues immediately. While an edit
is in flight, the viewer can collect two more stamps and queue them together.
It submits sooner if the stream becomes available or the stroke ends. A
group freezes one revision while preserving stamp order and per-stamp undo.
`stamp-to-submit` reports per-stamp latency and batch size.

Three runs per mode used headless Chrome 158, the 2 km world at 720p, a
reset camera, and a browser-timed 1.2 s stroke. Between-frame streaming was
enabled in both modes. This table reports the median across runs.

| Measurement | One revision per stamp | Held-stroke batching |
|---|---:|---:|
| 0.50 m smooth subtract drag, stamps / revisions | 20 / 20 | 25 / 20 |
| Same drag, p95 stamp-to-submit | 115 ms | 102 ms |
| Same drag, p95 frame interval | 27.8 ms | 31.3 ms |
| 1.20 m overlapping smooth union, stamps / revisions | 12 / 12 | 17 / 9 |
| Same overlap, wall time to the 11th stamp | 1,188 ms | 714 ms |
| Same overlap through the 11th stamp, bricks baked | 2,744 | 1,803 |
| Same overlap across the full stroke, p95 stamp-to-submit | 352 ms | 1,203 ms |

Batching saves work at equal progress and lets the brush admit more stamps
during the same hold. In the large overlap test, later stamps build a larger
shape and leave a longer queue to drain. The browser smoke verified one
undo removes one stamp and publishes the revised geometry.

### Camera retargeting experiment

Web retargeting was evaluated and removed. The viewer continues to drain
deferred camera work after movement stops.

To capture these routes with the current scheduler, add
`perf=1&perf_camera_probe=1` and run
`scripts/web_smoke.mjs` with `--camera-route sprint-return`,
`--camera-route sprint-turn`, or `--camera-route sprint-stop` and
`--perf-out /tmp/camera.json`. Each route starts a sprint from the scene's
home pose and changes direction or stops after 1.6 s. Camera samples check
27 points in the published finest-level grid at depths of 2, 4 and 6 m.
They measure available near-view cells, including resolved empty cells.
Stream samples report retargets, retained bricks and region publications.

Headless Chrome 158 captures used 720p with between-frame streaming enabled.
Recovery is the time after stopping until all 27 near-view samples stay
resolved for at least 125 ms. Values are medians of three runs for each
route and mode, except the broad latest-camera 2 km comparison used two.

| Route | Current scheduler | Latest-camera scheduler | Reversal-only scheduler |
|---|---:|---:|---:|
| 500 m world, 24 m/s sprint and reverse | 416 ms | 1,005 ms | 436 ms |
| 500 m world, 24 m/s sprint and 180° turn | 175 ms | 314 ms | 209 ms |
| 2 km world, 32 m/s sprint and reverse | 873 ms | 426 ms | 211 ms |

The broad scheduler reduces moving focus lag on the 500 m turn route
(19.6 m to 14.5 m at p95), while extending recovery after the stop. The
reversal-only mode did not redirect any transactions on the two 500 m
routes. Its differences there reflect run-to-run variation.
On the 2 km route, the reversal-only mode redirected work in two of the
three runs. Recovery ranged from 175–291 ms versus 213–1,100 ms for the
current scheduler. The median p95 frame interval was 23.7 ms versus 23.2 ms.

### Browser edit-planning workers

Streaming worlds plan edits off the main thread. Most generated worlds start
one worker; Sculpt starts a pool, sized from the reported CPU count and capped
at eight (or four when the count is unavailable). Set `perf_edit_worker=0` to
use serial planning, or `perf_edit_workers=N` to override the pool size.

Each worker loads the generated base once and retains its own planner and
caches between revisions. For a target of at least 512 direct cells, the viewer
splits the target cells into contiguous shards (roughly 256 cells each) and
sends each shard the same ordered authored suffix (sphere, sphere chain or
capsule tube) plus its cells. Cells the caller can already prove empty travel
with their shard as hints, so no worker walks them. Smaller targets stay on
the main thread, where the worker round trip would cost more than the local
plan. Each Wasm instance owns its memory and returns its prepared bricks; the
viewer combines the shards, checks the revision and every brick, and only then
commits the plan.

For revisions containing deformation wrappers, each shard also carries a
second `Uint32Array`. The Float64 request names the field IDs and shape tags
for cached base nodes and authored suffix nodes; the u32 payload carries sparse
lattice fingerprints, any lattice words the worker does not already have, and
each field's raw fingerprint plus recent warp stack. A worker caches lattices
by content fingerprint, so previews that share a lattice send only the recent
stack, while field-free requests leave the cache untouched. The viewer still
runs the stored-sample dominance proof and chooses target cells on the main
thread, so workers plan occupancy, active lists and field bounds for the exact
fields without receiving the per-slot sample-bound table. A field-carrying
request replaces the worker's referenced lattice set, keeping its cache
bounded by the current fields.

The viewer still admits transactions, finds dirty cells, and owns the atlas,
bake submission and publication. Camera planning and edits combined with a
camera move use the normal in-frame path. If any worker is unavailable,
returns an invalid reply or times out, the viewer finishes with serial
planning. Scenes and quality changes start fresh workers.

When replies arrive with time before the next frame and the background GPU
fence is clear, the viewer can bake the first prepared batch immediately using
the existing between-frame budget. Publication still happens in the frame
callback after every batch is ready.

With `perf=1`, `edit-worker-warmup` records when all workers became ready
(with a `workers` count), `edit-worker-submit` records request preparation,
total size, `fieldBytes`, `fields`, `lattices` and `shards`, and
`edit-worker-plan` emits one sample per shard.
Each plan sample carries `workerMs`, its shard index and count, and the worker's
phase breakdown: `decodeMs`, `plannerMs`, `occupancyMs`, `activeMs`,
`boundsMs`, `threads`, plus `activeRefs` and `maxActive` for the prepared
active lists. `workerMemoryBytes` reports the size of that worker's Wasm linear
memory. Sum the shard `workerMs` values for total CPU work; the `ms` of the
samples and `edit-to-submit` still show wall time. Compare `stamp-to-submit`
and frame timings in the control and worker captures.

Matched headless Chrome 158 runs in the 2 km world used 720p with
between-frame streaming enabled and the default single planning worker.

| Workload | Serial planning | Worker planning |
|---|---:|---:|
| 50-brick edit, median of three runs | 70 ms | 50 ms |
| 193-brick edit, median of three runs | 117 ms | 61 ms |
| 774-brick edit, median of two runs | 248 ms | 102 ms |
| Held stroke, p95 stamp latency, median of two runs | 387 ms | 212 ms |

The held stroke published a median of 13 stamps with serial planning and 17
with the worker. A separate 1,459-brick edit in the default 500 m world went
from 188 to 77 ms across two runs per mode. The worker used 5.8 MiB of Wasm
linear memory on that edit, 20.4 MiB on the 774-brick workload, and up to
29 MiB during the combined worker and batching check. For the 774-brick
workload the median request-to-application time was 52 ms, of which 47 ms was
spent in the worker. Latencies end at canvas submission.

Fixed-camera control, worker, and injected-failure captures matched
pixel-for-pixel on the 193-brick edit. The browser also verified per-stamp
undo with the worker and stroke batching enabled together.

### Editing while moving

Unresolved fine cells already fall back to a published coarser level. An edit
can update those coarse bricks without filling the missing fine cells.
An in-flight camera origin update can still delay admission of an edit.

`perf_edit_priority` now defaults to enabled. A local edit covered by the
published stack can take the next turn. The streamer can discard an unfinished
camera-only move, publish the edit on the existing stack, and let a camera
move publish before yielding again. Fine regions that stream in later use the
same edit revision. Set `perf_edit_priority=0` for the previous scheduler.
`cameraYieldsForEdits` counts the camera moves dropped by this policy. Very
small edits can be below the sampling resolution of the available coarse
level.

In three matched headless Chrome runs per mode on the 500 m world at 720p,
a 0.50 m smooth-union stamp during a fast strafe reached canvas submission
in a median of 487 ms on the current scheduler and 57 ms with edit
priority. Median time from enqueue to admission went from 430 ms to under
1 ms. The priority runs each yielded one unfinished camera move. Median
p95 frame interval during the strafe went from 20.5 to 21.3 ms.

When a camera-only update publishes, the viewer can now admit the oldest
covered edit against the new grids in the same frame and send its plan
request to the worker. The existing camera turn still gets to finish, and
the edit publishes after its own bake completes.

Three matched headless Chrome runs per build used the 2 km world at 720p,
the `hero_eye` pose, and a 2.8 s strafe with a held 0.5 m smooth cut.

| Metric | Previous | Same-frame admission |
|---|---:|---:|
| Queue-to-admission p95 | 19.0 ms | 2.0 ms |
| Stamp-to-canvas p95 | 46.9 ms | 45.6 ms |
| Canvas submission gap p95 | 27.2 ms | 27.0 ms |
| Stamps submitted | 55 | 58 |
| Moving frames with all 27 near probes resolved | 27% | 27% |
| Time to sustained probe recovery after stopping | 12.9 ms | 9.0 ms |

Values are medians across runs. Recovery requires all probes to stay
resolved for at least 125 ms. Each updated run still had one stamp above
280 ms when it arrived during the coarse origin move reserved for the camera.
Per-stamp undo passed in every run and in a separate worker-disabled capture.

#### Fine detail under the brush

After an appended brush edit publishes, the streamer prioritizes unresolved
L0 bricks in its footprint. It takes up to 512 bricks around the stamp center
and publishes the resulting patches together against the current edit
revision. The batch can cross region boundaries, such as a cut that extends
below a region edge on the ground plane. If the eye leaves the window,
the camera can recenter and try the footprint again on the new window.

The `pick` sample records `fineUnresolved` when the picked point lies in an
unresolved L0 cell. Stream samples count priority publications as
`editRegionPublications`. Compare those with the rendered change at the
brush pixel, since an edit revision can reach the canvas while that pixel
still uses a coarser field.

In an exploratory 720p Chrome comparison on Large World, a 0.1 m smooth
cut landed in confirmed unresolved L0 after moving into a new window.
With a 64-unit streaming budget, the cut reached its settled rendered
depth at the brush pixel after 82–83 ms in two runs with priority and
138 ms in one run with ordinary ordering. Coarse coverage showed a
partial depth change earlier. The GPU regression also covers a stamp
that produces no measurable depth change until L0 arrives.

### Browser brush pacing

The browser samples the live cursor after an active brush edit publishes,
with the existing repeat-rate cap. Explicit presses can still queue
immediately. When the stream is busy, the browser skips repeat opportunities
without storing stale cursor positions. `perf_stroke_wait=0` restores one
queued repeat for comparison. The opt-in batching experiment still uses its
own scheduling.

Picks reuse the latest authored revision, including queued edits, and fold
in any buffered stamps. A held brush can reuse a failed pick while the ray
and revision match. Starting another explicit press runs a fresh pick.

The browser smoke summary reports sample-to-enqueue, queue-to-admission,
admission-to-publication, publication-to-canvas, and post-release drain time.
It also reports blocked repeat callbacks and reused misses. When a render is
skipped, a later submitted revision can carry stamps from an earlier published
revision. The trace preserves both revision numbers and treats intervening
undo conservatively.

```sh
# One click during a sprint.
node scripts/web_smoke.mjs \
  --url "http://127.0.0.1:8080/?scene=large_world&quality=720&pose=hero_eye&perf=1" \
  --move-edit sprint-strafe --edit-mode 3 --click "640,680" --brush 0.5 --undo-last \
  --perf-out /tmp/sdf-edit-sprint.json --out /tmp/sdf-edit-sprint.png

# A held cut during normal-speed strafing.
node scripts/web_smoke.mjs \
  --url "http://127.0.0.1:8080/?scene=large_world&quality=720&pose=hero_eye&perf=1" \
  --move-edit strafe --edit-mode 4 --click "640,680" --brush 0.5 --hold-ms 2800 --undo-last \
  --perf-out /tmp/sdf-edit-strafe.json --out /tmp/sdf-edit-strafe.png
```

On the 2 km world at 720p in headless Chrome 158 on an M4 Pro, the two
sprint control runs took 149–218 ms from sampling to canvas submission
with edit priority off and 37–40 ms with it on. Typical work after admission
was about 24 ms in both modes. Two normal-speed strafe pairs retained 44–45
stamps per run and reduced queue-to-admission p95 from about 43 ms to
24–26 ms. The total stamp latency and release drain varied across pairs.
A 4.2 s drag with a 2 m smooth cutter reduced stamp-to-canvas p95 from
88 to 55 ms and release drain from 81 to 3 ms, with 91 and 86 stamps
respectively. On the same URL, run `--click 510,665 --drag-to 780,665
--edit-mode 4 --brush 2 --hold-ms 4200` to reproduce the drag.
A 3.2 s overlapping smooth union produced the same four stamps while the
viewer reused 77 missed picks and reduced p95 canvas submission gaps from
35 to 20 ms in an isolated baseline/updated pair with the same pacing policy.

#### Earlier baking of prepared brush edits

Matched headless Chrome runs on an M4 Pro used the 2 km world at 720p from
`hero_eye`. Each stamp kept its own revision. The comparison used two
captures per build for the 4 m cut and smooth union, and one per build for
the other strokes.

| Stroke | Stamp-to-canvas p95, previous → current | Canvas submission gap p95, previous → current |
|---|---:|---:|
| 4 m smooth cut drag | 61.5–77.1 ms → 61.1–61.2 ms | 27.1–27.2 ms → 27.4–27.6 ms |
| 2 m smooth cut drag | 57.3 ms → 42.6 ms | 29.5 ms → 29.7 ms |
| Overlapping 1.2 m smooth union | 111.4–112.0 ms → 91.5–93.9 ms | 20.7–21.4 ms → 19.6–20.9 ms |
| 0.5 m smooth cut during strafe | 46.2 ms → 47.6 ms | 26.8 ms → 27.6 ms |

The union used `--fly --edit-mode 3 --click 640,680 --brush 1.2
--hold-ms 3200 --timed-stroke`. All four union captures submitted eight
stamps and produced identical screenshots. Every run verified per-stamp undo.

### Mouse-look responsiveness

Fast mouse-look and orbit trace at up to 540p, with shadows and the same
camera projection. The selected trace resolution returns after 120 ms
without a fast turn. The canvas size stays fixed. Two asynchronous WebGPU
frame markers cap in-flight trace and canvas submissions. When both slots
are occupied the viewer still consumes input and advances streaming, and
the next submission uses the latest camera.

For a 2.4 s full yaw sweep in the 500 m world at 720p on the M4 Pro,
Chrome submitted frames about every 17 ms before the fix. Its GPU trace
pass reached 19.7–20.0 ms at p95 while the frame callback took 0.4 ms at p95.
Disabling streaming still left comparable GPU times. The gap from canvas
submission to observing the GPU timestamp was 364–381 ms at p95 across
two baseline sweeps and 18 ms with both changes. GPU pass time fell to
12.3 ms at p95.
The timestamp gap includes browser readback and polling and does not
measure when a frame reaches the display.

```bash
node scripts/web_smoke.mjs \
  --url "http://127.0.0.1:8080/?scene=fbm_world&quality=720&pose=hero_eye&perf=1&perf_gpu=1" \
  --camera-route look-sweep --expect-turn-quality \
  --perf-out /tmp/sdf-look.json --out /tmp/sdf-look.png
```

Use `look-ground` to repeat the sweep with a downward tilt. Add
`perf_turn_scale=0&perf_frame_queue=0` and omit
`--expect-turn-quality` for the baseline. In the capture, join
`gpu-trace` and `present-submit` by frame number. The `gpuMs` field
measures the trace pass itself. `frame-backpressure` records skipped
submissions and `render-submit.traceHeight` records the active
resolution. Timestamp samples can be sparse when the GPU is backed up.

## Measured

These world and preset measurements are renderer reference data. For product
sculpting performance, see [Grab preview measurements](#measuring-grab-previews)
and the [sculpting benchmarks](#verification).

Apple M4 Pro, Chrome 158 (headless `--headless=new` with WebGPU), Metal WebGPU
adapter, 720p output, HUD frame interval. These captures used field normals.

| Scene | Build | Bricks | Atlas | Memory | Static | Flying (8 m/s) |
|---|---|---|---|---|---|---|
| `large_world_2km` | 4.9 s | 100,731 | 38.4 % | 295 MiB | 57 fps | 45–49 fps |
| `fbm_world_500m` (540p) | 1.3 s | 112,088 | 42.8 % | 293 MiB | 57 fps | — |
| `csg` preset (720p) | 37 ms | 8,490 | 7.7 % | 137 MiB | 57 fps | — |

Build time is dominated by CPU planning and the 128 MiB atlas bake. The native
Metal build of the same scene builds in about 3 s.

In headless Chrome 158 at 720p in the 2 km world (`hero_eye`), a 1.20 m smooth
subtract stamp baked 774 bricks. Before between-frame streaming, two runs
took 571–607 ms from pointer press to first canvas submission, across 28–30
steps. Time between callbacks
accounted for 459–496 ms. An 8 ms edit deadline alone reduced one run to 299 ms,
and pairing it with 2,048 work units gave 167–172 ms over two runs. Increasing
work units alone gave 626 ms in one run. A 4 ms frame timer also reduced edit
latency in one capture, but caused intermittent host submission stalls over
100 ms even when the scene was stationary.

During the first three seconds of a flight at 8 m/s, the frame-only planner
reached its deadline in 102 of 126 planning steps. Increasing the work-unit
cap to 2,048 yielded about the same number of baked bricks (12.5k vs 12.4k).
Increasing the camera deadline to 8 ms raised that to 17.1k and reduced the
95th-percentile distance from requested to published focus from 8.2 m to
6.6 m. The 95th-percentile host callback also grew from 6.7 ms to 9.4 ms.
The flight values are single-run measurements at the same starting pose.

## Browser startup

The Pages build puts the Wasm version on the release's `<base>` tag. The
page starts a single Wasm fetch in the head and passes that response to
wasm-bindgen. Local builds still read `pkg/build.json` before the fetch so
rebuilding the bundle invalidates the cached URLs.

The chooser works while Wasm downloads and WebGPU starts. The first selection
builds one scene, installs viewport input handlers and starts the frame loop.
Closing the chooser opens an unsaved Clay Sphere. Direct project links open
the stored model in the first build. Use `?scene=sculpt` for probes that
wait on `__sdfReady` without interacting with the chooser.

### Startup measurements

Paired headless Chrome 159 WebGPU runs compared revision `09f1a5e` with
these changes. Both release builds used local gzip serving, the Pages
directory layout, disabled browser HTTP cache and `?perf=1`. Each pair
alternated which build ran first. The desktop profile used 1280×800,
20 Mbps and 50 ms latency (five runs per build). The phone simulation
used 390×844, 5 Mbps, 100 ms latency and 4× CPU slowdown (three runs per
build). It used the desktop GPU.

| Median time from navigation | Before | After |
|---|---:|---:|
| Desktop, chooser opens | 760 ms | 290 ms |
| Desktop, New sculpture | 1,094 ms | 611 ms |
| Desktop, Terracotta Portrait | 1,181 ms | 707 ms |
| Desktop, direct Clay Sphere link | 803 ms | 561 ms |
| Phone simulation, chooser opens | 2,299 ms | 728 ms |
| Phone simulation, New sculpture | 2,631 ms | 1,863 ms |

The probe recorded `showModal()` and chose a card 250 ms later. Sculpture
times end at the WebGPU queue completion callback for the first canvas
submission of the selected scene, before accounting for display scanout.
The early choice can beat the download. On the phone simulation the median
wait after tapping New sculpture grew from 91 to 881 ms while the total
wait fell by 768 ms. On desktop it went from 60 to 70 ms. Each card path
went from two scene builds to one.

## Port notes

- **Clock.** `sdf-gpu` used `std::time::Instant`, which panics on
  `wasm32-unknown-unknown`. Both the clipmap and brickmap renderers now import
  `web_time::Instant` (a `std::time` re-export off the web). The streaming
  planner therefore gets real deadlines on the web too.
- **Platform services.** `crates/sdf-platform-web` supplies a monotonic
  `performance.now()` clock. The optional message-based edit worker uses the
  same local planner as the native executor.
- **Present.** The clipmap writes an `Rgba8Unorm` texture. A blit samples it into
  the non-sRGB swap chain. Landscape uses the preset's 16:9 aspect and
  letterboxes as needed. Portrait traces into a narrower region of the same
  texture using the viewport's aspect, then fills the canvas.
- **Frame loop.** `requestAnimationFrame` is not reliably driven for a WebGPU
  canvas in headless Chrome, so the shell uses a `setTimeout` loop with a
  16 ms delay that adapts during deformation previews.
  Browser scheduling and WebGPU submission can add time on top of that delay.
- **Synchronous build.** Scene generation, clipmap planning and atlas bake
  submission still run on the main thread after selection. The GPU executes
  the bake asynchronously.
- **GPU waits.** `Device::poll(Wait)` is a no-op on WebGPU and returns
  `QueueEmpty`; the bake relies on submission ordering rather than a fence. The
  streaming classifier uses an async buffer map plus a per-frame `try_read`, not
  the blocking readback helpers the native snapshot/edit paths use.
- **Limits.** The device requests the WebGPU default limits. The atlas side is
  chosen from `maxTextureDimension3D` (512³ for worlds, 384³ for compact
  scenes), and the plan loop drops coarse levels if the adapter's atlas cannot
  hold the stack.

## Limitations

- Scene builds, camera planning and atlas packing run on the main thread.
- General editing brushes are spheres with flat or smooth union/subtract: no
  box or curve brushes or clear-all yet. Sculpt Add/Subtract uses the same
  per-dab sphere edits with one undo entry per dab; Grab uses one undo entry per
  deformation gesture.
- Live editing is available in `fbm_world`, `large_world`, `cake_world`, and
  `sculpt` with streaming enabled.
- Smooth additions over a deformation now use the edit-worker pool when they
  have at least 512 direct target cells. Workers cache the sparse deformation
  lattices by content fingerprint and receive only missing lattices plus the
  recent warp stack. Smaller edits stay serial, and revisions that change a
  deformation map itself still seed geometric edit boxes rather than
  proof-seeded target cells, so Grab previews and commits remain serial.
  The addition benchmark currently measures the 18-Grab centre probe at
  25.7–27.3 ms with field workers (off-centre 5.6–6.8 ms) and 71.6–99.6 ms
  with workers disabled; the undeformed worker baseline is 18.75–19.0 ms.
  The first edit that introduces a field, or follows a long field-free period,
  may plan from conservative bounds until the asynchronous sample-bound
  readback completes.
- Large Grab pulls can still exceed the sculpt slot budget. On the 320³ clay
  atlas an 80 cm brush pulled about 140 px attempted roughly 70k dirty bricks
  against about 57k free and was rejected/rebased; coarse-first publication
  reduces the repeated rebake cost but does not increase slot capacity.
- Changing the output resolution keeps the geometry but folds it into the new
  base, which clears the undo history (the HUD labels those edits as baked).
- Teacher/brickmap debug backends and snapshot capture remain native-only.

## Verification

`scripts/web_smoke.mjs` attaches to a Chrome DevTools endpoint, waits for the
viewer's `window.__sdfReady` bridge, reads the HUD, and writes a screenshot:

```bash
# Chrome with DevTools + WebGPU (headless works on macOS)
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless=new --user-data-dir=/tmp/chrome-sdf --remote-debugging-port=9222 \
  --remote-allow-origins='*' --enable-unsafe-webgpu --enable-features=WebGPU \
  --window-size=1280,800 --disable-background-timer-throttling about:blank &

python3 -m http.server 8080 --directory web &

node scripts/web_smoke.mjs --out /tmp/sdf-sculpt.png
```

Use a separate test profile for the project smoke test. It creates local
projects, checks the rendered surface after reload, verifies a file round trip
and rejects a truncated import. Add `--touch` for the compact controls.
On a versioned Pages deployment, add `--stale-release` to simulate a missing
project module during reload. The test checks that the app retries once and
reopens the same saved sculpture without leaving an error on screen.

```bash
node scripts/web_smoke.mjs --sculpt-projects --out /tmp/sdf-projects.png
```

The same script can exercise the Sculpt deformation brush in the browser. It
drives real pointer gestures through copper and Grab strokes, including a held
preview at the tenth stroke, then checks button and keyboard undo/redo, an undo
queued in the same frame as a new press, a following CSG cut, off-surface orbit,
a pixel comparison of the deformed patch, and a multi-dab Add drag whose dabs
undo individually.

```bash
node scripts/web_smoke.mjs \
  --url "http://127.0.0.1:8080/?perf=1" \
  --sculpt-deform --width 1280 --height 720 --warps 12 \
  --perf-out /tmp/sdf-sculpt-deform.json --out artifacts/sculpt_deform.png
```

`scripts/sculpt_addition_bench.mjs` is the follow-up benchmark for smooth
additions after Grab deformation. It builds the regular Clay Sphere with 20
smooth additions, applies 18 alternating Grabs at 30 cm and 100% Strength,
then adds eight 12 cm smooth spheres: four away from the deformation and four
over it. It runs the baseline and the deformed case with workers on and off
(`baseline`, `baseline-serial`, `deformed`, `deformed-serial`). It reports
edit-to-submit latency by group, dirty cells, worker plan use, plan frames,
phase time, long tasks, and sample-bound coverage (`sampleBoundsBefore`,
`sampleBoundsMax` and `maxAtlasInUse`). Use `--modes deformed` or
`--modes deformed-serial` to narrow a run, `--grabs N`, `--edit-ms N`,
`--settle-ms N` to test whether async sample readback is still behind before
the probes. `--out-image /tmp/prefix.png` saves each
mode's final canvas as `/tmp/prefix-<mode>.png` with the HUD hidden, for
worker-on/off visual parity checks.

```bash
node scripts/sculpt_addition_bench.mjs \
  --url "http://127.0.0.1:8080/" --out /tmp/sdf-sculpt-additions.json
node scripts/sculpt_addition_bench.mjs \
  --url "http://127.0.0.1:8080/" --modes deformed,deformed-serial \
  --out /tmp/sdf-sculpt-field-workers.json \
  --out-image /tmp/sdf-sculpt-field-workers.png
```

For default interactive performance, run the [live brush benchmark](model-editor.md#live-brush-benchmark).
Circle and parity tests explicitly use `perf_live_dabs=0` to isolate the direct bake path.
Use `--modes circle-full,circle` to compare full and incremental GPU baking.
The benchmark holds Add down for 20 revolutions on a 65-pixel-radius circle,
moves to fresh clay for four revolutions and returns for four more. It reports
canvas submissions per second, p95 submission gaps, skipped frames, dab latency
and reuse per two revolutions. Input sampling depends on frame pacing, so check
the final edit counts too. Add `--grabs 6` to apply six alternating 30 cm
Grabs along the first circle before timing. Each Grab settles fully before
the next gesture. The reported dab count excludes those Grabs.

For exact image checks, `--modes parity-full,parity` waits for each submitted
revision before moving to the next position. It compares the central 480×440
patch across both bake paths after smooth Add, copper, plastic and Subtract,
then checks that 12 undos and 12 redos restore the expected patches.
With `--grabs 6` it also compares the deformed patch before brushing,
after undoing the last Grab and after redoing it.
Use the default viewport and symmetry off for this test.

```bash
node scripts/sculpt_addition_bench.mjs \
  --url 'http://127.0.0.1:8080/?quality=720&perf_gpu=1' \
  --modes circle-full,circle --size 25 --out /tmp/sdf-circles.json
node scripts/sculpt_addition_bench.mjs \
  --url 'http://127.0.0.1:8080/?quality=720' \
  --modes parity-full,parity --out-image /tmp/sdf-parity.png
```

One paired run in headless Chrome 159 on Apple M4 Pro, 1280×720, default
LOD, 25 cm Add at 50% smoothness and 100% strength, finished with 673 dabs
in each mode. FPS measures canvas submissions. Latency runs from the sampled
dab to the submission containing it. Each row represents two revolutions.

| Stroke window | FPS full / incremental | Median latency full / incremental | p95 frame gap full / incremental | Reused references |
|---|---:|---:|---:|---:|
| First 48 dabs | 58.0 / 58.0 | 17.9 / 17.9 ms | 20.0 / 20.0 ms | 89.9% |
| Ending at 288 | 30.8 / 57.7 | 33.3 / 17.8 ms | 56.9 / 19.7 ms | 99.1% |
| Ending at 480 | 16.8 / 57.7 | 64.0 / 19.1 ms | 90.6 / 19.9 ms | 99.5% |
| First on fresh clay | 54.2 / 58.1 | 19.7 / 18.0 ms | 20.9 / 20.2 ms | 92.0% |
| Last on return | 13.6 / 53.0 | 93.4 / 21.4 ms | 126.2 / 20.1 ms | 99.0% |

These timings include worker planning, which still checks the edit history.
The cache only removes repeated sample evaluation and reference uploads.
The deterministic check produced identical images at all six checkpoints.

### Repeated Add after Grab

The same browser, hardware, viewport and brush settings with six Grabs
gave 673 Add dabs in each mode. The table shows the run with incremental
baking first. Each row covers two revolutions, so intermediate dab counts
can differ by one between modes.

| Stroke window | FPS full / incremental | Median latency full / incremental | p95 frame gap full / incremental | Reused references |
|---|---:|---:|---:|---:|
| First 48 dabs | 57.6 / 57.9 | 18.2 / 18.2 ms | 21.6 / 21.2 ms | 89.3% |
| Ending at 288 | 19.6 / 57.8 | 54.3 / 18.0 ms | 88.3 / 20.9 ms | 99.0% |
| Ending at 480–481 | 12.2 / 57.2 | 84.1 / 19.4 ms | 125.8 / 20.9 ms | 99.4% |
| First on fresh clay | 53.0 / 57.5 | 19.8 / 18.0 ms | 21.6 / 21.7 ms | 89.4% |
| First on return | 11.8 / 48.2 | 91.5 / 20.9 ms | 142.0 / 39.1 ms | 94.6% |
| Last on return | 10.8 / 57.0 | 108.2 / 19.7 ms | 157.6 / 20.8 ms | 99.5% |

The first window back on the deformed patch had lower reuse and longer
frame gaps than the second. An earlier full-first run also finished at
11.5 / 57.4 FPS with 673 dabs each.

The deterministic replay produced byte-identical PNGs between bake paths
at all nine checkpoints with default hit materials and again with
`&sculpt_material=baked`. Each replay finished with six Grabs and 240
brush dabs. The patches also matched their earlier states after Grab redo
and after undoing and redoing the 12 Subtract dabs.

```bash
node scripts/sculpt_addition_bench.mjs \
  --url 'http://127.0.0.1:8080/?quality=720&perf_gpu=1' \
  --modes circle,circle-full --size 25 --grabs 6 --out /tmp/sdf-grab-circles.json
node scripts/sculpt_addition_bench.mjs \
  --url 'http://127.0.0.1:8080/?quality=720' \
  --modes parity-full,parity --grabs 6 --out-image /tmp/sdf-grab-parity.png
```

### Close-up cursor movement

The primary ring follows hover events through a CSS transform. The frame
loop picks the latest position to update the projected radius, hit state
and symmetry guides. Press and stroke picks still use the same CPU surface.
When the shaded sculpt view stays unchanged, the presenter can blit the
existing texture. Camera, projection, resolution, shadows, revision and LOD
changes invalidate it. Every stream step does too, since fine refinement
can change the surface without publishing a new revision. Dynamic overlays
in the 3D scene, including live Grab warps, require a fresh trace.

The hover benchmark sends 120 moves after zoom and refinement settle. It
times each pointer event from its browser timestamp until a DOM observer
finds the ring centered on that position. A later event can supersede an
earlier one, so check `positioned` against `moves`. The timing excludes
display scanout. `p95HandlerToRingMs` starts at event delivery and excludes
browser input queuing.

Paired headless Chrome 159 WebGPU runs at 1280×720 with shadows enabled
gave the following results before and after the change.

| Close-up view | Median ring delay | p95 ring delay | Canvas submissions/s | Positions reached |
|---|---:|---:|---:|---:|
| Snow Cone Cottage | 12.1 → 2.0 ms | 22.2 → 3.0 ms | 24.6 → 57.2 | 114 → 120 |
| Cottage with both finer levels | 12.0 → 2.1 ms | 30.0 → 3.5 ms | 17.9 → 58.1 | 115 → 120 |
| Clay Sphere after 6 Grabs and 480 Add dabs | 9.5 → 2.0 ms | 19.3 → 17.1 ms | 57.0 → 57.3 | 113 → 120 |

Fresh CPU picks took at most 0.5 ms at p95 across these runs. With both
finer levels the cottage previously traced the same image 48 times during
hover. The updated build reused it for all 124 submissions. The dense clay
run still had some late browser events. Once the events arrived, p95
delivery-to-ring time was 0.3 ms. Moving the camera or changing the sculpture still
incurs the cost of rendering the changed view.

```bash
node scripts/sculpt_addition_bench.mjs \
  --url 'http://127.0.0.1:8080/?quality=720&scene=sculpt_snow_cone' \
  --modes hover --adds 0 --grabs 0 --zoom 800
# Append &lod_bias=1&lod_extra=always to the URL for both finer levels.
node scripts/sculpt_addition_bench.mjs \
  --url 'http://127.0.0.1:8080/?quality=720' \
  --modes hover --adds 480 --grabs 6 --zoom 430
```

### Growing edit history

Use `--modes history` to measure latency as the sculpture accumulates edits.
Each cycle adds 20 smooth spheres and subtracts 20 on the same grid. The
next click follows the first submitted frame for the previous click, so fine
refinement can overlap later clicks. The report compares the first and last
40 clicks and checks the final stroke and edit counts after refinement.
`--size` sets the radius in centimetres. For the previous fixed threshold,
add `?perf_progressive_cells=32768` to the URL.

```bash
node scripts/sculpt_addition_bench.mjs \
  --url "http://127.0.0.1:8080/" --modes history --history-edits 320 --size 40 \
  --out /tmp/sdf-sculpt-history.json --out-image /tmp/sdf-sculpt-history.png
```

`scripts/web_smoke.mjs` also exercises painting. It checks that holding produces
multiple stamps and that the edit count stops changing after release.

```bash
node scripts/web_smoke.mjs \
  --url "http://127.0.0.1:8080/?scene=large_world&quality=720&pose=hero_eye" \
  --fly --edit --click "640,600" --hold-ms 800 \
  --out artifacts/web_edit.png
```

`scripts/web_smoke.mjs` exits non-zero on a timeout, a page error, or a missing
render. The viewer exposes `__sdfReady`, `__sdfBuildMs`, `__sdfScene`, `__sdfError`,
`__sdfPointerLocked`, and throttled `__sdfFrames`/`__sdfCamera`/`__sdfTiming`
values for probes.

Run the harness without a scene override to check the opening dialog and all
four previews while the Wasm request is paused. The default smoke test presses
Escape, releases the request and verifies that Clay Sphere opens with Add selected.
Use `--touch` to verify startup in an emulated portrait
viewport. For brush gesture and symmetry checks, use `--sculpt-deform` or
`--sculpt-symmetry` with `?perf=1`.

For explicit world scenes the harness intercepts the Start button's
`requestPointerLock` call, simulates pointer capture and release, and checks
that **H** shows and hides the UI. Use `--fly` to keep gravity from changing a
camera pose for a capture. Use `?scene=cake_world` with `--touch` to check the
world's one-finger swivel, right-drag pan, pinch, and tap actions.

```bash
node scripts/web_smoke.mjs --url "http://127.0.0.1:8080/?quality=540" \
  --touch --out /tmp/sdf-sculpt-touch.png
node scripts/web_smoke.mjs --url "http://127.0.0.1:8080/?scene=cake_world&quality=540" \
  --touch --out /tmp/sdf-touch.png
```

## Camera streaming measurements

Run a repeatable camera route with the browser's WebGPU timestamp queries and
near-view coverage probes enabled.

```sh
node scripts/web_smoke.mjs \
  --url "http://127.0.0.1:8080/?scene=large_world&quality=720&pose=hero_eye&perf=1&perf_camera_probe=1&perf_gpu=1" \
  --fly --camera-route cruise-stop \
  --perf-out /tmp/sdf-cruise.json --out /tmp/sdf-cruise.png
```

`cruise-stop` flies forward at the scene's ordinary speed for 3.2 seconds.
Repeat with `sprint-return` and `sprint-turn` to test changes of direction. The
summary reports movement p95s and the first period after stopping with all
27 fine probes resolved for at least 125 ms. The probes sample the published
L0 grid at three depths and distinguish known empty, resident surface,
unresolved, and outside the fine grid. These are point samples of clipmap
coverage. Rendering can use a coarser level at a probe location.

Stream timings include CPU planning and upload time. Add
`perf_plan_breakdown=1` for occupancy, active-edit list, and field-bound
timings in the CPU planner. GPU trace and foreground bake samples are tagged
with their submitted frame number. Timestamp support and asynchronous readback
affect sample availability. Canvas submission gaps measure browser pacing up
to the WebGPU submission.

### First browser streaming pass

Exploratory runs used headless Chrome 158 on an M4 Pro, 720p, and the 2 km
world's `hero_eye` pose. Skipping occupancy summaries for L0 and L1 saves
16 KiB for each fully published fine level. For a recenter that uploads only
L0, measured upload size went from 1,064,960 to 1,048,576 bytes. The tracer
reads occupancy summaries starting at L2.

Caching the distance-bound check on each ordered edit reduced active-list
CPU time in a profiled cruise from 358 ms for 18.4k baked bricks to 204 ms
for 21.0k bricks, about 19.4 to 9.7 μs per brick. The 2 km build fell from
about 4.7 s to 3.3 s on the regular clipmap. The ordinary cruise still had a
canvas-submission gap of about 23 ms at p95.

A 10% forward focus bias improved fine coverage on the cruise and made
recovery much slower on some reversals and turns. Serving visible L0 regions
before coarser regions also produced mixed recovery and coverage results.
Both experiments were removed. At sprint speed, p95 reached 27 probes
outside the finest window. That makes time to publish a usable new window
the next sprint investigation.

Before removal of the browser's selective-detail path, a 1.2 m bridge cut
baked 249 fine bricks and reached canvas submission in 57 ms. Fine-patch
preparation took 20.3 ms on the main thread, and the four GPU compute passes
totalled 5.6 ms, excluding copies.

### Smaller Large World recenters

Large World streams both L0 and L1 in regions, with complete L2 fallback.
A recenter keeps the current L1 grid if it still contains the new L0 grid.
This keeps usable fallback data resident and lets L0 move without rebuilding
the adjacent coarse levels. Once L0 outgrows that margin, L1 can move and
fill its entering regions after publication. Add `perf_camera_regions=1`
to the same route URL to compare against the previous browser configuration.

Exploratory runs used headless Chrome with WebGPU on an M4 Pro at 720p,
with atlas normals and the `hero_eye` pose. The ranges cover three runs
with one regional level and two with the smaller recenter and two regional
levels. Recovery starts when movement stops and ends at the first period
with all 27 near probes resolved for at least 125 ms.

| Route | Moving focus lag p95, previous → current | Recovery, previous → current | Canvas submission gap p95, previous → current |
|---|---:|---:|---:|
| Cruise | 3.3–3.6 m → 2.1–2.3 m | 10–22 ms → 10–13 ms | 23.0–23.3 ms → 22.8–24.4 ms |
| Sprint and stop | 14.2–20.8 m → 14.4–14.5 m | 546–798 ms → 265–315 ms | 25.5–26.5 ms → 25.4–25.7 ms |
| Sprint and turn | 17.1–20.6 m → 13.3–13.5 m | 106–248 ms → 95–444 ms | 23.1–23.6 ms → 23.3–23.7 ms |
| Sprint and reverse | 14.2–18.7 m → 12.0–12.5 m | 109–755 ms → 168–657 ms | 22.8–23.4 ms → 22.7–24.7 ms |

During the cruise, the p95 count of probes outside L0 went from 9 to 2.
During each sprint it reached 27 in both configurations. The initial resident
count increased from 100,731 to 103,118 bricks with the same atlas allocation.
A smooth union during a sprint strafe reached canvas submission in 39 ms,
and per-stamp undo reached a later submission.

## Next steps

- Reduce startup and scene-switch latency in the sculpt workspace, including
  main-thread scene generation and initial clipmap planning.
- Reduce broad and mirrored stroke commit latency and time to visible fine
  detail, including Grab and Add/Subtract over deformed surfaces.
- Keep brush previews, picking, material blending, and frame pacing responsive
  over long edit histories and while orbiting sculptures.
- Measure atlas and preview memory, desktop and touch input responsiveness, and
  output quality in representative browser sculpting sessions.
