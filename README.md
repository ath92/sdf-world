<div align="center">

# SDF World

**A web-first 3D sculpting application powered by signed distance fields.**

Rust · Wasm · WebGPU · wgpu · WGSL

[**Live demo**](https://www.tomhutman.nl/sdf-world/) · [**Design plan**](PLAN.md) · [**Performance log**](PERF.md) · [**Documentation**](#documentation)

[![CI](https://github.com/ath92/sdf-world/actions/workflows/ci.yml/badge.svg)](https://github.com/ath92/sdf-world/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

</div>

[![Terracotta Portrait in the sculpt workspace](artifacts/sculpt_portrait.png)](https://www.tomhutman.nl/sdf-world/?scene=sculpt_portrait)

*Terracotta Portrait, one of four editable sculptures in the browser workspace.*

The browser sculpting workspace (`sdf-web`) is the primary product target. Start with a clay sphere or an authored sculpture, then add, carve, grab, mirror, and color the surface using a mouse or touch. Development prioritizes responsive brushes, surface quality, low-latency previews, and a smooth sculpting experience as edits accumulate. The native Rust viewer (`sdf-app`) supports development, profiling, and renderer verification.

SDF World represents sculptures using ordered signed-distance-field edits and sparse deformation fields. The GPU bakes the geometry into 8³ R8 distance bricks, stores them in one shared atlas, and streams a multi-level clipmap focused on the visible surface. Pixels come from the interpolated distance field, with material evaluation at the hit.

Edits rebake and publish affected bricks incrementally. Grab provides a live GPU preview while dragging and commits the deformation on release. The existing large-world scenes exercise the same renderer's streaming, capacity, and edit behavior as benchmarks and demonstrations.

> **Status** — Active sculpting prototype. Browser performance measurements use the reference Apple Silicon machine. See [Status and limitations](#status-and-limitations) and the [sculpting roadmap](PLAN.md#current-product-direction-browser-sculpting).

## Highlights

- **Add and Subtract.** Build or carve clay with adjustable brush size, strength, and smoothness. Undo and redo individual dabs.
- **Grab.** Pull existing geometry and its materials with a live GPU volume preview and one undoable deformation per gesture.
- **Mirror symmetry.** Combine X, Y, and Z reflection planes with adjustable offsets, mirrored brush cursors, and optional guides.
- **Materials.** Apply metal or clay-like finishes with editable color, metalness, and roughness. Smooth unions blend materials along with the geometry.
- **Desktop and touch sculpting.** A brush shelf, ring cursor, orbit and pan controls, and a compact mobile toolbar.
- **Incremental field rendering.** GPU-baked distance bricks, fine detail near the visible surface, a shared atlas, and browser edit-planning workers support interactive updates.
- **Local projects.** Browse saved work, duplicate sculptures, and export or import editable `.sdfworld` files. Choose a background for each sculpture under **⋯ → Scene background**.
- **[Model editor](docs/model-editor.md).** Pick named parts, transform them on the canvas and review selection-aware changes with the optional local Codex bridge. Switch to Sculpt to keep working with brushes.
- **[Shape studio](docs/shape-studio.md).** Build editable models from named parts, compare orthographic views, fit a silhouette and continue sculpting. Try the agent-authored elephant and rover from the opening screen. The [local modeling CLI](docs/shape-cli.md) works without API keys.
- **Four sculpting scenes.** Clay Sphere, Terracotta Portrait, Pip the Rover, and Snow Cone Cottage.

[![Default Clay Sphere workspace](artifacts/sculpt.png)](https://www.tomhutman.nl/sdf-world/)

*The default Clay Sphere workspace, ready for the first brush stroke.*

## Quick start

### Browser viewer

Requires the `wasm32-unknown-unknown` target, `wasm-bindgen-cli` **0.2.100**, and a WebGPU browser (Chrome/Edge 113+, Safari 18+, Firefox Nightly).

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.100
./scripts/build_web.sh --serve
```

Then open <http://127.0.0.1:8080/>. Choose **New sculpture** for a clay sphere, try an editable example, or reopen a recent sculpture. **Open file** imports a `.sdfworld` file. Direct scene and project links skip the opening dialog.

```text
?scene=sculpt
?scene=sculpt_portrait
?scene=sculpt_rover
?scene=sculpt_snow_cone
?scene=sculpt&quality=720&perf=1
?scene=cake_world
```

The page must be served over HTTP(S); `file://` will not load the wasm module. The hosted demo is at <https://www.tomhutman.nl/sdf-world/>.

### Native viewer

Requires Rust 1.85+ and a wgpu-capable GPU. Apple Silicon/Metal is the native reference and verification target. Other native GPU backends compile through wgpu but are not performance-tested.

```bash
cargo run --release -p sdf-app
```

The native viewer opens the CSG preset on the brickmap backend by default. Generated worlds open at their committed hero pose:

```bash
SDF_SCENE=large_world cargo run --release -p sdf-app   # 2 x 2 km world, nine levels
SDF_SCENE=fbm_world   cargo run --release -p sdf-app   # 500 m fBMSDF island, eight levels
SDF_SCENE=cake_world  cargo run --release -p sdf-app   # 94 m cake village
```

For the two generated worlds, pick a pose with `SDF_WORLD_POSE` (`hero_eye`, `hero_air`, `mid_air`, `far_eye`, `edge_out`, `cave`, ...). Press `C` to walk, `T` to edit, and `K` for the cut pipe.

### Headless renders

`sdf-cli` writes PPM images and keeps the reference backends available:

```bash
# GPU teacher, 1080p
cargo run --release -p sdf-cli -- \
  --scene csg --backend gpu --width 1920 --height 1080 --out csg.ppm

# CPU f64 reference
cargo run --release -p sdf-cli -- \
  --scene csg --backend cpu --width 640 --height 480 --out csg_cpu.ppm

# Scene list and options
cargo run --release -p sdf-cli -- --list-scenes
cargo run --release -p sdf-cli -- --help
```

Backends are `cpu` (f64 reference), `gpu` (tape teacher), `dense` (grid), and `brickmap` (single cascade, `exact` or `lossy`). The multi-level `clipmap` product path is used by the two viewers.

## Controls

### Sculpt workspace

| Action | Desktop | Touch |
|---|---|---|
| Sculpt | Drag on the sculpture | One-finger drag on the sculpture |
| Orbit | Shift+drag or drag off the sculpture | Two-finger drag or drag off the sculpture |
| Pan | Right drag | Three-finger drag |
| Zoom | Wheel | Pinch |
| Add / Subtract / Grab | Brush buttons | Brush buttons |
| Temporarily invert Add / Subtract | Hold `Alt` | — |
| Undo / redo | `Z` / `Shift+Z` or buttons | Buttons |
| Mirror symmetry | `M` or Symmetry settings | Symmetry settings |
| Adjust brush | Brush and Material popouts | Floating settings icons |
| Reset / frame camera | `R` / `G` | More settings |

Projects autosave in this browser. Use the project menu to export a `.sdfworld` backup or import an editable copy. See the [full sculpt controls and brush behavior](docs/web-viewer.md#sculpt).

### World and native viewer controls

| Action | Native (`sdf-app`) | Browser |
|---|---|---|
| Orbit / look | Left drag | Left drag |
| Pan | Right/middle drag, `Shift`+left drag | Right drag, `Shift`+left drag |
| Zoom | Wheel | Wheel |
| Fly | `WASD`, `Q`/`E` down/up | `WASD` or arrow keys, `Q`/`E` down/up |
| Walk / jump | `C` toggles walking; `Space` jumps | `C` toggles walking; `Space` jumps |
| Faster / slower flight | `Shift` 4× | `Shift` 4×, `Ctrl` 0.25× |
| Shoot a ball | — | Tap `Shift` or press `B` |
| Frame / reset camera | `G` / `R` | `G` / `R` |
| Toggle edit mode | `T` | `T` |
| Stamp / paint | Left press / hold | Left press / hold |
| Swap add and cut | `X` | `X` |
| Undo last stamp | `Z` | `Z` |
| Cut pipe | `K` | `K` |
| Debug views | Debug menu / `SDF_DEBUG` | `V` cycles |
| Performance panel | `P` | HUD; `?perf=1` for samples |
| Show/hide UI | — | `H` |
| Snapshot | `O` | — |
| Quit / release pointer | `Esc` | `Esc` |

The native viewer also has `M` for exact/lossy comparison on the single-cascade brickmap backend, `B` for a full clipmap rebuild, and `N` for the animation demo. The browser keeps its full control reference in [`docs/web-viewer.md`](docs/web-viewer.md#controls).

In browser world scenes on touch devices, drag with one finger to look around, pinch with two fingers to move along the camera axis, and tap to use the selected Brush or Shoot action.

## Scenes

| Scene | What it is |
|---|---|
| `sculpt` | Default browser workspace. A matte Clay Sphere for Add/Subtract and Grab, with configurable symmetry, materials, and undo/redo. |
| `sculpt_portrait` | Terracotta Portrait, an authored head with facial details. |
| `sculpt_rover` | Pip the Rover, an authored robot sculpture. |
| `sculpt_snow_cone` | Snow Cone Cottage, an authored cottage sculpture. |
| `materials` | Material showcase: brushed metal and matte plastic smooth-unioned into clay, a hard-union polished sphere, and two explicit materials blended together. |
| `cake_world` | A 94 m cut-open layer cake with four houses, biscuit paths, candy, and shell materials that continue through cut surfaces. |
| `large_world_2km` | Generated 2 × 2 km world: ground, hills, caves, ~400 structures with door and window cutouts, railings, bridges, and scatter rocks. 1,503 edits, nine clipmap levels, ~2 km draw. |
| `fbm_world_500m` | A 500 m island whose terrain is one 10-octave `FbmTerrain` primitive, using Inigo Quilez's fBMSDF construction. 387 edits, eight levels from a 16 m base, plus native fine-detail patches. |
| `three_uprights` | A walkable stone atrium inspired by Escher’s *Relativity*, with three gravity directions and a staircase shared by two of them. |
| `golden:*` | 24 deterministic CSG scenes (Menger sponges, trefoil knot, thin shell, orb cluster, ...) used by CPU/GPU parity and performance tests. |
| `example:*` | Extra stress scenes and demos, including periodic-repeat Menger sponges (`menger_mod2`, `menger_mod3`) and the clay sculpt workspace (`sculpt`). |
| presets | `sphere`, `box`, `torus`, `csg`, and `smooth`, available in both viewers and the CLI. |

`SDF_SCENE` accepts a preset, a generated world alias, or a `golden:` / `example:` name. In the browser use `?scene=...`. The browser catalog and full URL parameter list live in [`docs/web-viewer.md`](docs/web-viewer.md#url-parameters).

## How it works

```text
ordered SDF edits + sparse deformation fields
        │
        ├── edit BVH + per-brick active lists
        │
        └── 8³ R8 brick bake ──► shared atlas slots
                                      │
                           64³ pointer grid per level
                                      │
                         fine-to-coarse clipmap traversal
                                      │
                trilinear hit + field-gradient normal
                                      │
                    material lookup + sun visibility
```

A **recenter** moves each level's origin in whole bricks around the camera focus. Bricks are keyed by world-lattice coordinate, so a reused brick keeps its atlas slot and its baked data. Only the entering edge band is planned and baked; leaving slots go through a delayed retire list. Edits and camera moves share the same stream transaction, which is published only when the revision is complete.

The **bake** evaluates a brick from the subset of edits its AABB can touch, not the whole world. That active list is produced by an interval-dominance test over the edit BVH. Field values are quantized per brick, and the tracer samples the atlas with trilinear interpolation inside each brick, clipping marching to the brick boundary.

The **exact brickmap**, **dense grid**, and **GPU teacher** backends are retained as debugging and bake-value oracles. They are not the product path.

| Crate | Role |
|---|---|
| [`crates/sdf-core`](crates/sdf-core) | Portable core: scene graph, primitives, CSG, ordered edits, tape compiler, f64 CPU tracer, brick planning/bake, clipmap and streaming logic. |
| [`crates/sdf-gpu`](crates/sdf-gpu) | wgpu/WGSL renderers: tape teacher, dense grid, brickmap, multi-level clipmap trace/bake, materials, shadows, cut pipe. |
| [`crates/sdf-app`](crates/sdf-app) | Native winit + egui viewer: scene/backend/resolution pickers, camera, editing, HUD, snapshots. |
| [`crates/sdf-web`](crates/sdf-web) | Browser sculpt workspace: wasm-bindgen, WebGPU, desktop and touch brush controls, history, symmetry, browser edit-planning workers. |
| [`crates/sdf-cli`](crates/sdf-cli) | Headless CPU/GPU/dense/brickmap renderer and scene listing. |
| [`crates/sdf-harness`](crates/sdf-harness) | Image and G-buffer metrics, deterministic baselines. |
| `crates/sdf-platform-{native,web}` | Clock/platform services behind the wasm portability boundary. |

## Build and test

```bash
# CPU smoke gate: fmt, clippy, tests without GPU parity, wasm checks,
# native-API scan, and a headless reference render.
bash ci/gate.sh

# Metal verification: full tests including CPU/GPU parity, baseline checks,
# and a headless Metal render.
bash ci/metal_verify.sh

# Tests directly (GPU parity tests need Metal)
cargo test --workspace
```

### Browser sculpting verification

Run the browser smoke test and sculpting benchmarks against a local release build using the [Chrome/WebGPU setup](docs/web-viewer.md#verification).

```bash
# Default workspace startup
node scripts/web_smoke.mjs --out /tmp/sdf-sculpt.png

# Add/Subtract, Grab, and undo/redo
node scripts/web_smoke.mjs --url 'http://127.0.0.1:8080/?perf=1' \
  --sculpt-deform --out /tmp/sdf-sculpt-deform.png

# Edit latency over a growing sculpt history
node scripts/sculpt_addition_bench.mjs --url 'http://127.0.0.1:8080/' \
  --modes history --history-edits 320 --out /tmp/sdf-sculpt-history.json
```

Use the [Grab preview benchmark](docs/web-viewer.md#measuring-grab-previews) to measure preview cadence, commit latency, and fine-detail refill. Evaluate startup time, responsiveness, frame pacing, edit history, and memory on desktop and touch workloads in the browser.

### Renderer benchmarks

Native measurement examples live in `sdf-gpu`. The committed numbers were captured on the reference M4 Pro; Apple Silicon frame times vary with power state, so compare runs captured under the same conditions. The world workloads exercise renderer capacity and streaming.

```bash
# Plan, bake, and render every committed pose of the 2 km world at 1080p
cargo run --release -p sdf-gpu --example clipmap_measure -- \
  harness/perf/clipmap_seed0.json

# Camera-following flythrough (1200 frames, perf JSON)
cargo run --release -p sdf-gpu --example clipmap_flythrough -- \
  harness/perf/clipmap_flythrough.json

# Edit-freshness gate on the 2 km world (Metal, AC power)
python3 scripts/phase8_gate.py --quick
```

## Repository layout

```text
crates/          Rust workspace (core, GPU, app, web, CLI, harness, platforms)
web/             Browser page, styles, edit worker, wasm output in web/pkg/
artifacts/       Curated screenshots and captures
docs/            Design, implementation, and performance notes
harness/         Performance JSON and deterministic baselines
scripts/         Web build, visual review, smoke test, Phase 8 gate
ci/              CPU smoke gate and Metal verification
PLAN.md          Sculpting roadmap and historical renderer design
PERF.md          Performance log and negative results
WEB_PORTABILITY.md  Web-portability contract and decision log
```

## Status and limitations

- **Performance** — On 2026-12-20, headless Chrome/WebGPU on the reference M4 Pro at 720p measured about 55–57 submitted Grab previews/s on Clay Sphere and Terracotta Portrait (including mirrored strokes). Clay Sphere's 40-dab CSG workload saw median input-to-submit times of 35.9–37.9 ms across symmetry configurations. See the [sculpt measurements](docs/web-viewer.md#symmetry-measurements). Older [world benchmarks](docs/web-viewer.md#measured) provide renderer reference data.
- **Lossy by design:** the product hit path has no exact per-pixel tape refinement. The teacher, dense grid, and exact brickmap are retained as oracles for bake and parity tests, not as the product image-quality gate.
- **Browser constraints:** scene generation and initial clipmap planning are synchronous on the main thread. Large Grab pulls can exceed the available brick slots, and deformation commits and fine-detail refinement can take longer than the live preview.
- **Editing scope:** general editing brushes are spheres with flat or smooth union/subtract; the sculpt workspace uses the same per-dab sphere edits for Add/Subtract plus a Grab deformation brush (undo is per dab or per deformation gesture), and the cut pipe is a fixed capsule cutter. Proof-seeded additions in deformed scenes can use the browser edit-worker pool; revisions that change a deformation map still take the geometric serial path. There are no box or curve brushes, mesh import, or rigid-body physics/collision meshes yet.
- **Verification scope:** Metal is the verified GPU backend. Vulkan/DX12 compile through wgpu but are not performance targets. CPU-only CI covers correctness and wasm compilation, not rendering parity.

## Documentation

| Topic | Document |
|---|---|
| Sculpting roadmap, renderer architecture, and historical milestones | [`PLAN.md`](PLAN.md) |
| Sculpting workspace, brush behavior, controls and benchmarks | [`docs/web-viewer.md#sculpt`](docs/web-viewer.md#sculpt) |
| Sculpting deformation design and implementation | [`docs/sculpt-deformation-plan.md`](docs/sculpt-deformation-plan.md) |
| Performance log, measurements, rejected ideas | [`PERF.md`](PERF.md) |
| Multi-level clipmap design | [`docs/clipmap.md`](docs/clipmap.md) |
| Camera-following streaming and recentering | [`docs/clipmap-streaming.md`](docs/clipmap-streaming.md) |
| Edit revisions and the 60 Hz edit gate | [`docs/phase8-implementation-plan.md`](docs/phase8-implementation-plan.md) |
| Browser shell, URL parameters, profiling | [`docs/web-viewer.md`](docs/web-viewer.md) |
| 2 km world content and capacity | [`docs/large-world-scene.md`](docs/large-world-scene.md) |
| 500 m fBMSDF terrain world | [`docs/fbm-world-scene.md`](docs/fbm-world-scene.md) |
| Selective-detail design and historical measurements | [`docs/selective-detail.md`](docs/selective-detail.md) |
| Sun-shadow implementation | [`docs/sun-shadows-plan.md`](docs/sun-shadows-plan.md) |
| Materials, smooth material blending, opacity feasibility | [`docs/materials-plan.md`](docs/materials-plan.md) |
| Brickmap design and bake-value oracles | [`docs/brickmap-design.md`](docs/brickmap-design.md) |
| Web-portability contract | [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md) |
| Research notes and references | [`research/notes.md`](research/notes.md) |

## Acknowledgements

The renderer follows the field-only, multi-level clipmap direction explored in [Mike Turitzin's dynamic SDF engine talk](research/turitzin-dynamic-sdf-engine-video.md). The 500 m terrain uses Inigo Quilez's [fBM SDF construction](https://iquilezles.org/articles/fbmsdf/). See [`research/notes.md`](research/notes.md) for the full set of references.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT), at your option.
