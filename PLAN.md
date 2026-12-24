# SDF World — product direction and renderer plan

See the [interactive modeling roadmap](docs/interactive-modeling-plan.md) for the current implementation and user validation checkpoint.

**Current direction (2026-12-22):** web-first interactive 3D sculpting. The existing field-only renderer and incremental edit infrastructure support the sculpting product.

## Current product direction: browser sculpting

The default experience is Clay Sphere (`?scene=sculpt`) in `sdf-web`, with a project menu and a gallery of saved work and examples. The priority is making it feel natural to build, carve, reshape, and color a sculpture on both desktop and touch devices.

### Priorities

- **Brush experience:** responsive Add/Subtract and Grab, accurate picking and brush cursors, predictable strength and falloff, reliable undo/redo, and mirrored strokes.
- **Surface and materials:** stable silhouettes and normals while orbiting or editing, consistent material blending and deformation, and finer detail where the user is working.
- **Sustained interaction:** maintain responsive previews as CSG edits and deformations accumulate. Reduce commit latency, refinement time, and memory pressure, including broad and mirrored strokes.
- **Browser experience:** improve startup, input responsiveness, frame pacing, desktop and touch navigation, and the usability of the sculpt controls. Use the same WebGPU path across browser capabilities.

### Local projects and file export

- [x] Autosave editable sculptures in IndexedDB and support importing and exporting the same versioned `.sdfworld` document. Keep storage separate from the document format so a backend can store the same projects later.
- [x] Replace the scene picker with a project menu for **My sculptures**, **New sculpture**, **Rename**, **Duplicate**, **Import file** and **Export .sdfworld**. Show a warning beside the project name only if autosave fails. In the gallery, separate **Recent** projects from **Examples**. Open examples as editable copies.
- [x] **Per-project scene background.** Add **Scene background** below **Output** in the existing **… → More settings** panel on desktop and touch. Offer preset swatches, a custom color picker and a reset to the starting scene’s default. Preview changes immediately without changing the model’s materials, lighting or reflections.
  - Use the following sRGB colors sampled from the gallery mockup as the midpoint of the studio backdrop. Keep the subtle vertical shading. Use the same backdrop in the viewport and gallery thumbnails.

    | Starting scene | Default background |
    | --- | --- |
    | Terracotta Portrait | Mint `#C5D9CF` |
    | Pip the Rover | Apricot `#F6D9BB` |
    | Snow Cone Cottage | Periwinkle `#C7D2E5` |
    | Clay Sphere / new sculpture | Existing mint studio backdrop |

  - Store the chosen color in the project document. Fall back to the starting scene’s default when the field is absent. Refresh the thumbnail when the background changes.
  - Verify that a background-only change triggers autosave, survives reopening, duplication and file export/import, and leaves other projects and built-in examples unchanged.

### Performance and verification

Use the browser release build on representative desktop and touch workloads. Measure time to first usable frame, input-to-submit and where available GPU completion, changed-preview cadence, release-to-commit latency, time to visible fine detail, frame interval percentiles, and memory. Include Clay Sphere and authored sculptures with short and long edit histories, repeated Grab gestures, and symmetry. The [browser sculpting benchmarks](docs/web-viewer.md#measuring-grab-previews) and [verification scripts](docs/web-viewer.md#verification) provide the current workload definitions and reference measurements.

The native Metal viewer, headless reference renderers, and parity tests support renderer development and correctness. Large World, fBM World, and Cake World serve as renderer and streaming stress cases. Validate product performance claims on sculpting workloads in the browser.

### Architecture

Continue using the ordered SDF edit representation, field-only clipmap geometry, shared brick atlas, and incremental publication. Sculpt adds sparse inverse deformation fields, GPU volume previews, hit-point material evaluation, and browser edit-planning workers. See the [sculpt deformation plan](docs/sculpt-deformation-plan.md), [materials plan](docs/materials-plan.md), and [web-portability contract](WEB_PORTABILITY.md).

---

## Historical renderer plan (2026-11-16)

The numbered sections below preserve the original game-world renderer design, implementation milestones, and reference targets. Use the current product direction above to prioritize new work. The original targets describe the world-scale renderer benchmark program.

**Native reference target for this plan** — 60 fps at 1080p on Apple Silicon/Metal, with a ~2 km draw distance over a 2 × 2 km world and runtime SDF edits.

**Rendering model:** lossy, field-only brickmap rendering. No exact per-pixel tape evaluation.

**Companion notes:** [`research/notes.md`](research/notes.md), [`research/turitzin-dynamic-sdf-engine-video.md`](research/turitzin-dynamic-sdf-engine-video.md), [`docs/large-world-scene.md`](docs/large-world-scene.md)

**Historical plan:** see the git history of this file for the earlier modeling-first plan.

---

## 0. TL;DR

Build a game-world renderer, not a high-precision modeling renderer.

1. **World = ordered SDF edits.** Geometry is a mutable list of shaped edits with union/subtract/smooth operations. An AABB tree over those edits is shared by the CPU and GPU.
2. **Field-only renderer.** Bake 8³ R8 distance bricks into one shared atlas, then render by interpolating those stored distances. Hit points and normals come from the trilinear field. There is no exact tape evaluation at the hit.
3. **Multi-level clipmap LOD.** A stack of nested 64³ brick-pointer grids, each 2× the extent of the previous one, centered on the camera and following it. The near level has small cells; far levels have larger cells, keeping screen-space brick size roughly constant.
4. **Fast updates.** Edits invalidate only the bricks whose world AABBs changed. Camera movement reuses nearly all bricks and bakes only the new edge bands. Updates are budgeted across frames so rendering stays at 60 fps.
5. **Optional oracles only.** The existing teacher, dense grid, and exact brickmap modes remain useful for debugging and visual spot checks. They are not product paths, not performance targets, and not correctness gates.

**The two hard problems are not the brick shader.** They are:

- **scaling the edit evaluator** so a brick never evaluates 10k edits when only a dozen can affect it; and
- **making clipmap recentering cheap**, so camera movement does not trigger a full rebake.

Everything else follows from the video’s architecture and the existing brickmap work in this repo.

---

### Decision summary

| Decision | Choice | Confidence | Revisit if |
|---|---|---|---|
| Product target | Real-time game-world SDF renderer | High | — |
| Platform | Apple Silicon/Metal first; wasm/WebGPU stays a compile-only guardrail | High | Web becomes a product target |
| Resolution/frame | 1080p, 60 fps target; p50 ≤16.7 ms, p95 ≤20 ms | High | Thermal/power data proves unreachable |
| Draw distance | ~2 km over a 2 × 2 km world | High | Atlas capacity or overdraw makes it infeasible |
| Render quality | Lossy field-only; no exact refine | High | Faceting/edge wobble is unacceptable for the game’s art direction |
| LOD | Multi-level clipmap stack centered on camera | High | A single cascade meets the 2 km target after profiling |
| Level overlap | Ring/annulus ownership in production; full nested grids for the first prototype | Medium | Ring implementation blocks delivery for too long |
| Brick layout | 8³ R8 values covering 7³ cells | High | R16F or smaller bricks win a measured bake-off |
| Atlas | Shared 3D R8 atlas across all levels | High | Atlas capacity cannot hold 2 km with culling |
| Atlas budget | 512³ R8 = 128 MB preferred; up to ~1 GB for the 2 km target | Medium | Reference GPU cannot hold it at 60 fps |
| Edit model | Ordered SDF edits + shared AABB tree | High | The authored CSG graph cannot be flattened to edits |
| Bake evaluator | Per-brick active-edit lists | High | A different pruned-program scheme is measurably better |
| Updates | Dirty bricks, budgeted rebake, retire list | High | Full rebake is fast enough at the target scale |
| Shading | Simple clay/direct lighting first; game presentation later | High | Lighting becomes the critical path |
| Physics | Deferred; separate milestone if the game needs it | High | Collision becomes a v1 requirement |
| Verification | 60 fps + update consistency + visual review; exact parity is advisory only | High | Regressions cannot be caught without a stronger oracle |

The rest of this document explains and qualifies these choices.

---

## 1. Goals, non-goals, assumptions

### Goals

- Render large, editable SDF game worlds at **1080p60** on the reference Apple Silicon Mac.
- Reach a **~2 km draw distance** over a 2 × 2 km world with bounded memory and roughly constant screen-space brick size.
- Use **field-only rendering** as the product path: trilinear reconstruction, field-gradient normals, no exact per-hit tape work.
- Support **dynamic edits**: add/remove/move SDF edits and change their parameters while the camera moves.
- Keep the world interactive: typical edits and camera motion should not drop rendering below 60 fps; heavy edits may be queued across frames.
- Keep the rendering architecture portable enough to compile for wasm/WebGPU, without making web performance a v1 target.
- Keep a small set of optional oracles (teacher, dense, exact brickmap) for debugging and low-resolution visual checks.

### Non-goals for this direction

- **Exact modeling experience.** No sub-voxel exact refinement, no modeling-grade silhouette guarantees, no teacher parity gate.
- **B-rep or mesh export.** The renderer is the product; a collision mesh may be added later for physics.
- **A full editor UI.** The existing viewer plus a thin edit API is enough to drive the renderer work.
- **Path tracing, GI, or material authoring.** Direct lighting and a small material model are enough until rendering is fast and stable.
- **Physics, gameplay, and collision.** The video uses Jolt plus a CPU marching-cubes mesh; that is a separate milestone, not part of this rendering plan.
- **Cross-platform performance parity.** Metal is the verification target. Vulkan/DX12 can compile; they are not performance targets.
- **Web performance parity.** Keep `sdf-core` wasm-clean as a guardrail; do not build a web verification tier.

### Assumptions

| Assumption | Default | Why it matters |
|---|---|---|
| Reference machine | Apple M4 Pro (current machine), Metal | All 60 fps and memory numbers are measured here |
| Minimum machine | M1 Max-class, with reduced draw distance or resolution if needed | Prevents tuning exclusively to the newest GPU |
| Target resolution | 1920×1080, 1 spp, native | Defines the ray and shading budget |
| Frame budget | 16.7 ms p50, ≤20 ms p95 | 60 fps is the headline requirement |
| Draw distance | ~2 km | Drives level count and atlas size |
| World scale | 2 × 2 km benchmark world | Large enough to exercise clipmaps |
| Edits | 10k active edits v1; 100k as a stretch target | Drives active lists and edit BVH |
| Update model | Dynamic edits and camera recentering | Both invalidate bricks |
| Brick size | 8³ R8 samples / 7³ cells | Keeps the existing bake/atlas work |
| Pointer grid | 64³ cells per level = 448³ effective cells | 512³-class resolution at every level |
| Level count | 9 at a 16 m base extent for 2 km | The video does not pin a count; the target does |
| Atlas budget | 128 MB preferred; up to 1 GB for the target | A 512³ R8 atlas is 128 MB; 1024³ is 1 GB |
| Total acceleration memory | ≤1.5 GB max, ≤1 GB preferred | Atlas + maps + trees + active lists |
| Memory model | One shared atlas across levels | Separate 128 MB atlases per level would not fit |
| Precision | Camera-relative or focus-relative world coordinates | Keeps f32 stable over kilometres |
| Shading | Clay + sun/sky first; simple PBR later | Geometry/LOD must stabilize before materials |
| Physics | Deferred | Collision is a separate CPU/GPU problem |

**Note on “no exact SDF evaluation.”** We still evaluate the SDF when baking brick samples. What we remove is the per-hit, per-pixel exact tape pass. The model is: evaluate the SDF at 8³ brick samples, then render the interpolated field.

---

## 2. Target architecture

### 2.1 Stack

| Layer | Choice | Notes |
|---|---|---|
| Language | Rust (2024 edition) | Shared core; wasm-clean as a guardrail |
| GPU | `wgpu` (Metal backend) | Apple Silicon/Metal is the only verified backend |
| Window/UI | `winit` + `egui`/`egui-wgpu` | Existing app shell |
| Math | `glam` | f32 GPU; f64 CPU oracle |
| Scene/edit authoring | Existing `sdf-core` builder + thin edit API | No node editor required |
| Compute | WGSL compute shaders | Bake, traversal, updates |
| Testing | Metal image/perf harness + CPU pointwise checks | Exact parity is advisory, not a gate |
| Profiling | `wgpu` timestamps where available + CPU timers | Counters and per-pass timings |

The existing stack is the right one. The change is what the renderer optimizes for.

### 2.2 Frame pipeline

```
Scene edits / camera input
          │
          ├── edit BVH update (CPU)
          │        │
          │        └── dirty brick query for every level
          │
          ├── camera pose ──► clipmap focus + level origins
          │        │
          │        └── recenter test / new edge bricks
          │
          ▼
   dirty brick queue (edits first, then visible recenter bands)
          │
          ▼
   GPU bake (active edit list per brick) ──► shared R8 atlas
          │                                      │
          ▼                                      ▼
   map/meta/tree update ──► publish ─────► field-only clipmap traversal
          │                                      │
          └────────── retire old slots ◄─────────┘
                                                 │
                                                 ▼
                                      shading + present
```

Every frame has two independent jobs:

1. **Keep the rendered world stable at 60 fps**, using the previously published maps/atlas while updates are in flight.
2. **Spend a bounded budget on updates**, prioritizing edits and visible recenter bands.

### 2.3 Frame budget

| Work | Budget | Notes |
|---|---:|---|
| Clipmap ray traversal | 9–12 ms | Dominant at 1080p; field-only hits |
| Shading | 2–3 ms | Clay/direct light; simple sun shadows are inline in the trace ([plan](docs/sun-shadows-plan.md)) |
| Update bake/upload | 2–4 ms | Dirty bricks only; budgeted |
| CPU edit/BVH/recenter | 1–2 ms | Parallelized if needed |
| Headroom | 1–2 ms | OS, presentation, spikes |

The exact split will move. The constraint is hard: **p50 ≤16.7 ms at 1080p** on the reference machine for the 2 km benchmark. If the renderer cannot meet it at native 1080p, reduce internal resolution or draw distance before dropping the 60 fps target.

### 2.4 What changes from the current code

Keep:

- `sdf-core` scene/CSG/tape evaluator and CPU oracle.
- The 8³ brick layout, R8 quantization, shared atlas idea, bake workgroup shape.
- The field-only hit path and trilinear-gradient normals.
- The app viewer, harness, and Metal verification infrastructure.

Refactor:

- Single cascade → **multi-level clipmap stack** with shared atlas.
- Scene AABB-derived domain → **explicit per-level domains** with camera focus.
- Per-brick pruned tapes → **active edit lists** for the bake path (the tape remains for authoring/oracle).
- Full rebuild → **dirty-brick updates** for edits and camera recentering.
- 512³ single atlas → **shared atlas with a free list/retire list**, sized for the target world.
- Exact/teacher parity gates → **optional oracle checks**; the primary gates are performance and update consistency.
- The viewer already starts in lossy mode; the CLI/library still default to exact until the clipmap path lands, then align the default with the product path (Phase 5).

Retire from the product path:

- Exact tape refinement at the hit.
- Teacher/dense bake-off as a phase gate.
- “Full-quality settle on mouse-up” as the interaction target. The new target is continuous 60 fps, with edits queued if necessary.
- Modeling-specific material/authoring promises.

### 2.5 Why not the alternatives

| Alternative | Why not as the primary path |
|---|---|
| Single cascade | Cannot cover 2 km at near-camera detail with bounded memory; one domain either coarsens the whole world or wastes memory near the camera. |
| Exact per-hit refinement | Costs a tape evaluation per hit, scales with edit complexity, and defeats the 60 fps target. |
| Dense grid | O(N³) memory at 2 km; no local updates at the required scale. Keep as a small-scene oracle. |
| Mesh + rasterization | Loses the editable SDF world and introduces meshing/regeneration latency. The video uses meshing only for physics. |
| Hardware ray tracing/SVS | Fastest in some studies but not portable and not necessary for a primary-ray brickmap renderer. |
| Path tracing | Far outside the 60 fps direct-lighting target. |

---

## 3. Research synthesis: what the video is doing

### 3.1 The clipmap architecture in the video

From the transcript at [11:36–12:43](research/turitzin-dynamic-sdf-engine-video.md#L129-L137):

- A single grid of brick pointers is replaced with **a set of nested grids**, each successive grid **double the size** of the previous level.
- All levels are **centered on and follow the player**.
- Bricks **double in size at level transitions**, so their on-screen size stays roughly constant.
- The author reports ~2×10⁷ brick-map cells for a 2.5 km draw distance, versus >2×10¹³ cells for a dense single-resolution grid — roughly a 10⁷× reduction.
- The video does **not** state a fixed count of three levels. “Three” is a common implementation choice, but the count is a parameter of the base extent and draw distance. Our 2 km target needs 9 levels at a 16 m base extent.

This is the same family as:

- **Geometry clipmaps** (Losasso & Hoppe): nested grids centered on the viewer, rings to avoid storing the same region at multiple levels.
- **UE5 global distance field**: camera-centered clipmaps with local updates.
- **AMD Brixelizer cascades**: 64³ voxel cascades around a center, 8³ bricks, shared R8 atlas, cascade-by-cascade marching.

### 3.2 The rest of the video that matters here

- **One byte per distance**, clamped to about ±half a cell diagonal, because only the surface matters. Our R8 bricks already do this.
- **8³ bricks** “inspired by Dreams, works well.”
- **AABB tree over SDF edits** does three jobs: raycast narrowing, evaluation culling, and deciding which bricks to re-evaluate after an edit.
- **Incremental brick regeneration** is not mathematically exact, but “works well enough” for the interaction set. We accept that trade and test update consistency instead of exactness.
- **No mesh for rendering.** A mesh is cheap to draw but expensive to regenerate at fidelity. We keep field rendering.
- **Marching cubes only for physics**, on CPU threads, deliberately coarse. Deferred here.

### 3.3 What the video does not solve for us

- It does not give a traversal/frame-time budget or a 60 fps breakdown.
- It does not quantify LOD transition artifacts or normal seams from trilinear gradients.
- It does not describe per-brick active lists for 100k edits.
- Its world is a game with a player-centered clipmap and a physics loop; our viewer has a free camera and no physics yet.

The plan borrows the architecture, not the exact implementation.

### 3.4 Numbers to keep in mind

| Quantity | Value | Source |
|---|---|---|
| Video brick | 8³, one byte per distance, ±half cell diagonal | video 08:00–10:06 |
| Video clipmap reduction at 2.5 km | ~2×10⁷ cells vs >2×10¹³ dense (~10⁷×) | video 12:43 |
| Brixelizer cascade | 64³ voxels, 8³ bricks, shared R8 atlas | GDC 2024 |
| Brixelizer atlas | 128 MB R8 | GDC 2024 |
| Dream evaluator | 54k primitives in 0.227 s | Evans 2015 |
| JCGT SBS brick | 7³ cells / 8³ values | JCGT 2022 |
| Tight-box win | 20–31% frame time | EG 2023 |
| UE5 global DF | camera-centered clipmaps, local updates | UE5 docs |

These are context, not promises.

---

## 4. Core world representation

### 4.1 Ordered SDF edits

The game path uses an **ordered edit list**, matching the video:

```text
world = edit[0] op edit[1] op ... op edit[N-1]
```

Each edit has:

- a primitive/CSG subtree,
- a world transform,
- a boolean op (`union`, `subtract`, `smooth_union`, `smooth_subtract`, maybe `intersect`),
- a blend radius where applicable,
- a material ID (later),
- a stable ID and a version,
- a conservative world AABB expanded by blend/shell/offset margins.

The existing CSG graph remains the authoring and oracle representation. A scene that can be flattened to an ordered edit list is the primary path; deeper graphs can be supported later or evaluated as a subtree edit.

Why ordered edits:

- The video’s incremental update logic is edit-centric.
- The AABB tree over edits is easy to update.
- A brick only needs the edits whose expanded AABBs overlap it.
- Material assignment and gameplay edits map naturally to edits.

### 4.2 Edit BVH

Maintain an AABB tree over edits, shared CPU↔GPU:

- **CPU:** update after edits; query “which edits can affect this brick?” and “which bricks does this edit dirty?”
- **GPU:** optional for bake/ray queries; the first implementation can use CPU-built active lists uploaded per dirty brick.
- Node data: AABB, first child/leaf range, edit count.

The tree is rebuilt or refit on edits. A refit is preferred for small transforms; a rebuild is acceptable when the edit count changes. The update budget pays for it.

### 4.3 Bake evaluator: active edit lists

The current per-brick pruned-tape approach works for compact scenes, but its tape corpus does not scale to large edit counts (see [`PERF.md`](PERF.md)). The game path uses a different bake path:

1. Query the edit BVH for a brick’s expanded AABB.
2. Store a compact **active edit list** for that brick (edit IDs + op/order data).
3. The bake shader evaluates only the active edits, in order, with the same CSG semantics as the CPU oracle.
4. Inactive edits contribute identity (`+∞` for union, zero for subtraction, etc.).

This trades a large per-brick tape corpus for a shared edit program plus per-brick lists. It also makes edits cheap: add/remove an edit changes lists only for bricks near that edit.

The bake path must be checked against the teacher at the **brick coordinates**: for every edited/dirty brick, compare all 512 stored samples (decoded from R8) with the global teacher/CPU oracle at the same world positions. This catches a missing active edit, a wrong operation order, a bad bounding-box margin, or a stale brick after an update. See §9.5.

The tape remains:

- the authoring representation,
- the CPU/f64 oracle,
- the exact debug renderer if someone explicitly enables it.

The bake path may eventually compile short active lists into a pruned program when that is faster. Measure first.

### 4.4 Bounds and Lipschitz safety

Every edit/subtree stores a conservative world AABB and a Lipschitz bound `L` so bake classification and traversal step scaling remain safe.

- Rigid transforms preserve `L`.
- Non-uniform/down-scale increases `L` by `1/min(|s|)`.
- Smooth ops expand bounds by `k`.
- Offset/shell expand by the offset/thickness.
- Unbounded ops (unbounded noise, infinite repeat) are not allowed in the game path unless they declare finite bounds.

For the field-only renderer, `L` is used for the bake/step safety and classification. It is not used for exact refinement.

### 4.5 Thin features

Field-only rendering has no exact fallback. A feature thinner than roughly two voxels can disappear, especially at far levels. Mitigations:

- Keep conservative candidate bricks even when all 8³ samples have the same sign; mark them `UNCERTAIN`.
- Near the camera, the fine level’s cell size should be small enough for the game’s thinnest visible features.
- Use one-brick overlap between levels to avoid losing surfaces at boundaries.
- Test thin shells/railings in the large-world benchmark and document the minimum feature size by level.
- If a specific feature must never disappear, place it in the fine level’s range or increase the base resolution.

This is an accepted lossy trade, not a correctness promise.

### 4.6 Materials

Materials are not the first problem. Start with a clay material and a per-edit material ID if needed. Do not bake RGB into bricks. A material lookup can come from the edit list at the hit once shading work starts. Volumetric material stamping is a later feature.

**Update (2026-12-14):** per-edit metalness/roughness materials with smooth geometric blending are now implemented for the clipmap path; see [`docs/materials-plan.md`](docs/materials-plan.md) §12. World-space paint remains the base albedo. Material mixtures are baked at 4³ samples per brick in a lazily allocated half-resolution atlas rather than evaluated per hit; smooth unions blend materials with the geometry weight, and scenes with no explicit materials keep the legacy shading path. Opacity is not implemented and remains a separate renderer problem.

---

## 5. Brickmap and shared atlas

### 5.1 Brick format

- **8³ stored samples** covering **7³ cells**, boundary samples duplicated.
- Per-brick R8 scale/bias; `0.5` represents zero; distances clamp to about ±half a cell diagonal.
- One brick = 512 bytes in the atlas.
- Brick map cell = one 7³-cell region at the level’s resolution.

For a level with pointer grid `G=64`:

- effective cells per axis: `7G = 448`;
- bricks per full level: `64³ = 262,144`;
- a fully populated level would occupy the whole `512³` R8 atlas (128 MB), which is why levels share the atlas and only surface bricks are allocated.

### 5.2 Shared atlas

All clipmap levels allocate bricks from one shared R8 3D atlas. This is essential: separate 128 MB atlases per level would immediately exceed the memory budget.

| Resource | Format | Baseline | Purpose |
|---|---|---|---|
| `brick_atlas` | 3D R8 | 512³ = 128 MB | All levels’ 8³ bricks |
| atlas staging | packed R8 | dirty-region batches | Bake and update upload |
| `brick_meta` | 32 B/brick | 8 MB per 262k bricks | AABB, scale, flags |
| pointer grids | `u32`/cell | 1 MB per level at 64³ | cell → global brick slot |
| trees/level | ~32 B/node | few MB per level | Traversal |
| active edit lists | compact | proportional to dirty/visible bricks | Bake evaluator |

**Atlas budget:** start at 512³ (128 MB), which the scene estimate in
[`docs/large-world-scene.md`](docs/large-world-scene.md) §6 puts at ~40% occupancy for the target
world. If measurements exceed it, plan for an atlas of **up to 1 GB** (1024³ R8 = 2,097,152 brick slots) if measurements show the surface-brick count requires it. The atlas size is a tunable: memory, capacity, and cache behavior all trade off.

Do not silently drop bricks when the atlas is full. Either:

1. reduce draw distance / level count,
2. evict far/offscreen bricks using an explicit policy,
3. enlarge the atlas within budget, or
4. fail the build with a clear diagnostic.

### 5.3 Authoritative data and updates

The atlas is a sampled R8 texture for rendering. Updates go through dirty-brick staging:

- bake dirty bricks into a small packed-R8 staging buffer,
- copy their 8³ regions into the sampled atlas,
- never copy the full atlas per frame.

This keeps edit/update uploads proportional to the dirty set. A full packed mirror of the atlas is optional for debugging; it is not required for rendering.

For pointer grids, prefer **storage-buffer arrays with per-level offsets** so update shaders can write them directly. A sampled `r32uint` texture mirror is optional if profiling shows it helps. Do not make the sampled texture the only copy if it blocks incremental writes.

Per-brick metadata and tree nodes live in storage buffers. A global slot allocator assigns atlas slots across levels.

### 5.4 Bake pipeline

Full build:

1. Mark candidate bricks for each level from edit AABBs and conservative interval tests.
2. Allocate global atlas slots.
3. Compute per-brick active edit lists.
4. Bake 8³ samples into staging.
5. Quantize to R8, compute per-brick scale, tight AABB, flags.
6. Copy dirty regions into the atlas.
7. Build/publish per-level pointer grids and trees.

Incremental build:

1. Map an edit’s old/new AABB into each level’s cell range.
2. Mark dirty bricks in each level.
3. Bake only those bricks, into newly allocated slots where necessary.
4. Update pointer grids/meta/tree.
5. Retire old slots after the renderer can no longer reference them.

The bake shader evaluates only active edits for the brick. A brick with no active edits is empty and gets no slot.

### 5.5 Traversal inside a brick

The field-only path is the product path:

```text
t = brick entry
while t < brick exit:
    p = ray.origin + ray.dir * t
    d = sample_brick_trilinear(p)
    if d < epsilon:
        hit_t = interpolate previous sample to epsilon
        return field_hit(hit_t, analytic_trilinear_gradient)
    step = max(abs(d) * safety, min_step)
    t += step
```

- Use a safety factor (0.8–0.9) for trilinear overshoot.
- Clamp to the brick exit; do not interpolate across brick boundaries.
- A bounded field-only scan closes grazing/boundary silhouettes.
- Normals are the analytic gradient of the same trilinear interpolant. Faceting at voxel boundaries is accepted; filtering/dual-voxel normals are a later quality lever.
- No exact tape evaluation, no exact bisection, no tape normal.

### 5.6 Empty-space traversal

Two options remain:

- **AABB tree per level:** better for sparse worlds and tight brick boxes.
- **DDA over the pointer grid:** simpler and cache-friendly for dense surface coverage.

The current renderer uses DDA. For clipmaps with many levels, start with the existing DDA to reduce risk, then measure a tree/hybrid. Tight per-brick AABBs remain a cheap win and should be kept.

---

## 6. Multi-level clipmap LOD

### 6.1 Level geometry

For level `L`:

```text
extent_0 = base_extent
extent_L = base_extent * 2^L
cells_L  = 7 * G                    // 448 with G = 64
cell_L   = extent_L / cells_L
brick_L  = 7 * cell_L
origin_L = snap(focus - extent_L/2, brick_L)
```

Example for the 2 km target (settings to tune; nine levels reach ±2048 m):

| Level | Extent | Cell size (448 cells) | Brick size (7 cells) |
|---:|---:|---:|---:|
| 0 | 16 m | 3.6 cm | 25 cm |
| 1 | 32 m | 7.1 cm | 50 cm |
| 2 | 64 m | 14.3 cm | 1.0 m |
| 3 | 128 m | 28.6 cm | 2.0 m |
| 4 | 256 m | 57 cm | 4.0 m |
| 5 | 512 m | 1.14 m | 8.0 m |
| 6 | 1024 m | 2.29 m | 16 m |
| 7 | 2048 m | 4.57 m | 32 m |
| 8 | 4096 m | 9.14 m | 64 m |

The table is illustrative. The base extent should be chosen so the near field has the detail the game needs; the level count should cover the draw distance with one extra level. The video’s “three levels” is not a requirement; it is a parameter choice.

### 6.2 Focus and camera direction

**Position drives the level centers. Direction drives visibility and update priority.**

- The primary focus is the camera eye (or a small forward-biased focus point, see below).
- Levels are recentered when the focus moves by more than a brick-sized threshold, not every frame.
- Snap each level’s origin to a multiple of its own brick size so movement shifts whole bricks and existing bricks remain valid.
- Use hysteresis (e.g., recenter after ½–1 brick of movement) to avoid oscillation when the camera jitters.

**Direction-aware behavior:**

- Frustum-cull bricks during rendering (rays only touch visible regions naturally, but per-level culling avoids traversing offscreen levels).
- Prioritize update/bake work by frustum visibility, then distance.
- Optional: bias the focus forward by a fraction of the fine extent (`focus = eye + forward * bias`) when the camera is moving, so detail is spent where the player looks. Keep the bias small and quantized; rotating the camera should not churn the whole clipmap.
- Do not rotate the clipmap with view direction. Rotating a cubic grid would invalidate everything; direction should affect culling/priority, not grid orientation.

### 6.3 Level coverage: rings vs full nested grids

Two implementations:

**Full nested grids (prototype):**

- Every level covers its full cube, including the center.
- Fine levels are traversed first; coarse levels duplicate the center but are only used if finer levels miss.
- Simplest to implement and debug. Memory duplication is measurable.

**Ring/annulus ownership (production):**

- Level 0 owns the center cube.
- Level L owns the shell between `extent_{L-1}` and `extent_L`.
- Coarse levels do not store bricks in the center region; the fine level is authoritative there.
- Traversal clips each level to its shell, fine→coarse.
- One-brick overlap at boundaries prevents cracks.
- This is the geometry-clipmap form and is the memory-efficient target for 2 km.

Plan: implement full nested grids first for visual validation, then switch to ring ownership if memory measurements show duplication matters. Keep a debug flag to switch modes for comparison.

**Measured (2026-11-16):** both modes are implemented. Ring removes 21 % of the
bricks at `hero_air` (69,368 versus 88,133) with the same rendered surface, so it
is the default. Traversal owns the centre through the fine levels in **both**
modes: full nested only duplicates the *plan*; allowing a coarse duplicate to
source a ray where the fine level missed turned a 64 m brick over a tower into a
wall in the sky. The two modes now render the same image.

### 6.4 Traversal across levels

For a primary ray:

1. Start at the finest level whose outer AABB the ray intersects.
2. Clip the ray to that level’s owned region.
3. March bricks fine→coarse.
4. If a level yields a hit, shade it and stop.
5. If the ray exits the fine level with no hit, continue in the next level’s shell.
6. Stop at the draw distance.

For a camera inside level 0, this is a simple outward march through shells. For a free camera outside the fine cube, determine the level whose shell contains the entry point and start there; the focus-following design keeps the camera near the center in normal play.

Boundary rules:

- One-brick overlap at shell boundaries.
- Never interpolate across a level boundary; each level uses its own field.
- A ray should not hit the same surface twice at two levels. The fine level is tested first and owns its region.
- Test grazing rays at level corners and transitions explicitly.

### 6.5 Memory pressure and LOD policy

The atlas is the scarce resource. Track:

- allocated bricks per level,
- atlas occupancy,
- bricks rejected due to capacity,
- surface bricks per square metre at each level.

If capacity is short:

1. Reduce the draw distance or level count.
2. Evict far/offscreen bricks (with a stable policy and a visible diagnostic).
3. Increase the atlas size if the memory budget allows.
4. Increase `base_extent` (coarser near field) or reduce the near-field resolution.

Do not silently produce holes by dropping bricks.

### 6.6 LOD quality levers

- Base extent and cell size.
- Level count and draw distance.
- Brick size (8³ is the default; smaller bricks improve thin features at a metadata cost).
- Normal filtering/dual-voxel gradients.
- Anti-aliasing/temporal accumulation.
- Dynamic resolution scale as a last resort.

The 60 fps target has priority over native resolution; prefer reducing internal resolution or draw distance before breaking the frame budget, and make the trade explicit in the HUD.

### 6.7 Debug views

Add clipmap-specific debug views:

- color by level,
- level boundaries/rings,
- atlas occupancy and free slots,
- bricks baked this frame,
- focus point and recenter threshold,
- per-level brick counts and memory,
- LOD transition heatmap,
- field SDF at hit and normal source.

These views are as important as the renderer for tuning LOD.

---

## 7. Updates

### 7.1 Camera-following recenter

When the focus moves:

1. Compute new snapped origins for each level.
2. Shift the pointer-grid windows by whole bricks (reuse existing brick data).
3. Mark newly entering edge bricks dirty; retire bricks that left the grid.
4. Bake the new edge bricks on a budget.
5. Keep rendering with the old published map until the new bricks are ready.

Clipmap recenter is mostly a **remap**, not a rebake. Only the boundary bands need new samples. If the camera flies quickly, the boundary bands can be large; cap the per-frame edge work and temporarily use the coarser level until the fine edge is ready.

### 7.2 Dynamic edits

For each edit:

1. Compute the old and new world AABB, expanded by blend/shell/offset margins.
2. Query the edit BVH and each level’s grid to find dirty bricks.
3. Bake dirty bricks with their new active edit lists.
4. Update pointer grids, metadata, and trees.
5. Publish atomically; retire old slots after two frames.

The dirty region must include **both old and new AABBs**. Moving an edit out of its old region without invalidating the old bricks leaves ghost geometry.

### 7.3 Update scheduling and budget

Priority order:

1. Edits that affect visible bricks.
2. New edge bricks in the fine level (to avoid visible holes when moving).
3. New edge bricks in coarse levels.
4. Offscreen/prefetch work.

Per-frame budget: start with 3–4 ms GPU and 1–2 ms CPU. If the queue exceeds it, keep rendering with the previous published data and show a small “updating” indicator. Do not block the render thread on a readback or a full atlas copy.

Use a **retire list**: an old atlas slot is not reused until the renderer can no longer reference it. A two-frame retire window is sufficient for a single in-flight frame; validate with explicit tests.

### 7.4 Update consistency tests

- **Incremental vs full rebuild** after a sequence of edits and camera moves: same camera, same frame, compare images/maps within quantization tolerance.
- **Move-out-of-old-AABB**: old region must be cleared.
- **Edit-then-revert**: original state restored within quantization.
- **Bake values after edits**: every dirty brick’s 512 samples match the teacher at the same coordinates within R8 quantization (§9.5).
- **Recenter equivalence**: after moving the focus and recentering, the render matches a fresh build at the same pose (within LOD transition tolerance).
- **Brick reuse**: no retired slot is referenced by the published map.
- **Budget overrun**: the renderer keeps the last published state and does not render holes.

These replace the old exact-render correctness gate. Exact field values are not the goal; bake values within quantization, visual consistency, and structural consistency are.

---

## 8. Rendering and shading

### 8.1 Field-only hit path

This is the product path described in [§5.5](#55-traversal-inside-a-brick). There is no exact refinement. The quality bar is:

- no holes or ghost geometry,
- no obvious crack artefacts at brick or level boundaries,
- acceptable voxel-scale wobble/faceting for the art direction,
- stable normals within a level, with documented level-transition behavior.

### 8.2 Normals

- Start with the analytic trilinear gradient.
- Add optional filtering/dual-voxel normal reconstruction if faceting is too visible.
- Do not reintroduce exact tape gradients in the product path.

### 8.3 Shading

Start simple:

- clay albedo + sun/sky direct lighting,
- optional SDF AO/shadow rays using the brick field (no exact tape),
- tone mapping.

Later game presentation can add materials, shadows, and post-processing. Do not block clipmap/60 fps work on material parity.

The current scope is a **simple sun-shadow visibility ray** per hit, inline in
the existing trace ([plan](docs/sun-shadows-plan.md)). It reuses the clipmap
traversal, needs no G-buffer/history/second pass, and stays off by default.
AO and one-bounce GI are a later track ([long-term plan](docs/shadows-gi-plan.md));
do not mix them into the first shadow slice.

### 8.4 Anti-aliasing and resolution

- 1 spp at native 1080p first.
- Add TAA or a cheap post AA after the frame budget is stable.
- Dynamic resolution is a fallback, not the baseline.

---

## 9. Performance plan and acceptance

### 9.1 Targets

| Metric | Target | Notes |
|---|---|---|
| Frame time, 1080p | p50 ≤16.7 ms, p95 ≤20 ms | 2 km benchmark, 1 spp |
| Frame time, M1 Max-class | 60 fps at reduced draw distance/resolution | Document the reduction |
| Typical edit update | ≤4 ms GPU, ≤2 ms CPU per frame | Edits queued if over budget |
| Camera recenter | No frame >20 ms p95 during flythrough | Edge bakes budgeted |
| Memory | ≤1.5 GB acceleration, ≤1 GB preferred | Atlas + maps + trees + lists |
| Atlas capacity | No holes; explicit pressure counters | Fail visibly if full |
| Atlas bake values | Max error ≤ R8 quantization; no unexplained sign flips | Teacher sampled at the same brick coordinates |
| LOD transitions | No cracks; visual review + image diff | Not an exact parity gate |
| Update consistency | Incremental vs full within tolerance | Automated |
| Shader compile | No frame hitch on first use | Warm/cache pipelines |

### 9.2 What to measure

- GPU pass times: traversal, shading, bake, update, copy.
- CPU: edit BVH, dirty query, recenter, upload.
- Counters: bricks visited/ray, levels visited/ray, empty-space skip, steps/ray, atlas occupancy, dirty bricks/frame, retire list size.
- Bake-values: max/mean absolute error, sign flips, saturation count, and boundary-sample mismatches against the teacher at the same coordinates.
- Memory: atlas, maps, trees, active lists, transient staging.
- Quality: LOD transition screenshots, near/far detail, thin-feature visibility, update ghosts.

### 9.3 Benchmark scenes

| Scene | Stresses |
|---|---|
| `large_world_2km` | 2 km world with terrain/structures, level count, atlas capacity, memory — content specified in [`docs/large-world-scene.md`](docs/large-world-scene.md) |
| `clipmap_flythrough` | Camera motion, recenter band size, hysteresis, p95 frame time |
| `edit_stress` | 10k edits, moving/digging edits, active lists, dirty rebuild — reuse `ten_thousand_spheres` |
| `lod_boundary` | Camera crossing level boundaries, cracks/seams |
| `thin_features` | Railings/shells at near and far levels |
| `compact_oracle` | Existing golden scenes, low-res field-only sanity vs teacher/dense |
| `edit_sequence` | Incremental vs full rebuild consistency |

### 9.4 Acceptance

- 1080p60 p50/p95 on the reference machine for the 2 km benchmark.
- Memory within budget; atlas pressure reported.
- No visible holes, ghost geometry, or level-boundary cracks in the review captures.
- Dynamic edits and camera flythrough do not produce frame spikes above the p95 budget for the benchmark edit set.
- Incremental/full-rebuild image comparisons pass the agreed tolerance.
- Bake-value oracle tests pass at every edited/updated brick and on a deterministic sample of the full build.
- A documented list of known lossy limitations (thin features, normals, LOD popping).

### 9.5 Bake-value oracle tests

Full-image teacher parity is no longer a gate, but **the teacher remains the right oracle for the atlas values themselves**. A ray can be wrong because of traversal, LOD, or shading; a bake-value test isolates the bake. This is cheap, precise, and directly validates the active-list evaluator, pruning, quantization, and update invalidation.

At a brick lattice point with world position `p`:

```text
q       = atlas_byte(p) / 255
d_atlas = (q - 0.5) * brick_scale
d_teacher = teacher_sdf(p)          // global tape or CPU f64 oracle
step    = brick_scale / 255
```

Acceptance:

- If `|d_teacher|` is inside the stored range, `|d_atlas - d_teacher| ≤ 0.5 * step + f32_epsilon`.
- If the true distance is outside the stored range, the byte must be saturated and the decoded value must be at the clamp; compare against the clamp, not the true distance.
- If `|d_teacher| > 2 * step`, the signs must match. Near zero, a sign flip within quantization is allowed.
- Adjacent bricks must agree at duplicated boundary samples after decoding to world distance (within one quantization step; scales may differ).
- An active-list/pruning bug shows up as an error much larger than quantization, often concentrated in one brick or one edit boundary.

Test strategy:

- **Fast CI:** deterministic stratified sample of bricks and all 512 samples within each selected brick; CPU f64 oracle for compact scenes. Include surface and `UNCERTAIN` bricks, all levels, and every brick touched by a test edit.
- **Update path:** after every edit, compare all 512 samples of every dirty brick against the teacher. This is the strongest check that dirty-region invalidation and active-list rebuild are correct.
- **Large-world smoke:** GPU teacher samples a deterministic subset of bricks per level, including level boundaries and recenter bands.
- **Boundary test:** explicitly compare the shared face samples of adjacent bricks across level and cell boundaries.
- **Regression:** store max/mean error and sign-flip counts in the performance JSON; fail on an unexpected increase, not on absolute lossy-rendering quality.

This is not a return to exact rendering. The teacher is evaluating sparse bake coordinates, not per-pixel hits, and the result is measured against the R8 representation rather than demanding bit-exact field values.

---

## 10. Milestones

The current repo already has Phases 0–4 (teacher, dense, single-cascade brickmap, exact + lossy modes). The new plan starts from that baseline. Estimates are for one experienced graphics engineer; ranges include debugging.

### Phase 5 — World-scale foundation (3–4 weeks)

- Explicit `BrickmapDomain` (origin, extent, cells) for planner/renderer.
- Shared atlas allocation/free list/retire list.
- Ordered edit list + edit BVH; per-brick active lists.
- Field-only bake path using active lists; tape remains oracle.
- Bake-value oracle tests: decoded atlas samples vs teacher SDF at the same coordinates, including all 512 samples of edited/dirty bricks (§9.5). Flattener parity over the existing goldens plus a 3-scene `edit_golden` sibling set per [`docs/large-world-scene.md`](docs/large-world-scene.md) §9.
- `large_world_2km` scene generator and baseline counters; content and camera poses per [`docs/large-world-scene.md`](docs/large-world-scene.md).
- **Done:** one high-res level can cover a large world domain, active lists keep bake time bounded, the atlas allocator works under churn, and bake-value oracle tests pass within R8 quantization.

### Phase 6 — Clipmap core (3 weeks)

- 3–9 level stack with per-level pointer grids, metadata, trees.
- Full nested grids first; ring/annulus mode behind a flag.
- Fine→coarse field traversal and composite hit selection.
- Camera focus and snapped origins; debug views for levels/occupancy.
- Lossy rendering at 1080p for the large-world scene.
- **Done:** multi-level clipmap renders the 2 km scene, near/far detail is correct, and level transitions are visually acceptable.

**Status (2026-11-16): closed.** Nine levels at a 16 m base reach ±2048 m on one
512³ R8 atlas: 3.6 cm cells / 25 cm bricks at level 0, doubling per level. Ring
ownership is the default (69,368 bricks at `hero_air`, 26.5 % of the atlas;
98,519 at `hero_eye`, 37.6 %) with full nested grids kept behind a flag (88,133
at `hero_air`, 33.6 %; same surface at IoU > 0.99). The bake packs one edit
corpus into per-brick active lists across all levels; traversal is fine-to-coarse
and focus-relative. All six committed poses render at 1080p in 6–33 ms p50
(60 fps is Phase 9's target). The viewer opens the world on the clipmap backend
and `B` rebuilds around the camera; streaming and incremental updates remain
Phases 7–8. Design, measurements, and known thin-feature limits:
[`docs/clipmap.md`](docs/clipmap.md). Two correctness bugs found after the first
captures are fixed and pinned by CPU and GPU tests: a surface exactly on a brick
face could lose its solid-side brick (planner zero margin), and a torus interval
reported its hole as solid, so active-list culling dropped edits inside it
(`scaled_rings` gaps). Exit verification is in place: a per-pose teacher
no-holes gate (160×90, 8×8 coverage blocks), shell-face/corner/grazing tests on
CPU and GPU, an occupancy panel in the viewer, and clipmap captures plus the
gate in `scripts/review.sh` and `ci/metal_verify.sh`.

### Phase 7 — Camera-following streaming (2–3 weeks)

- Recenter in brick-sized steps with hysteresis.
- Edge-band dirty detection and budgeted bake.
- Reuse/remap existing bricks; retire old slots.
- Frustum-aware update priority; optional forward focus bias.
  - **Status:** frustum-aware priority is in; `SDF_FOCUS_BIAS` drives forward
    bias through the viewer and the initial stream build.
- **Done:** a scripted 60 fps camera flythrough shows no holes or frame spikes above p95 budget.

**Status (2026-11-16): implemented on `feature/clipmap-streaming`.** A recenter
is atomic: the published origins and pointer grids keep rendering until every
entering edge brick is baked, then the maps/origins swap and leaving slots go
through the retire list. Bricks are keyed by world lattice coordinate and keep
their atlas slot, so only the entering three-slab band is planned; ring
ownership changes are a thin shell around the finer cube. Planning uses a
cached, batch octree descent (`CellPlanner`), the GPU bakes four-word jobs into
reused cell/instruction buffers and copies one 8³ region per brick, and the
viewer streams by default (`B` is still a full rebuild). A 60k-brick entering
cap is the fast-flight fallback: the published stack stays up instead of
starting an update that cannot publish. The 1200-frame 1080p flythrough measures
p50 11.4 ms / p95 16.5 ms / p99 38.3 ms; a slowed 4800-frame run does 167
recenters. The absolute 60 fps target remains Phase 9. Exit tests: core
recenter-equivalence against a fresh plan, GPU streamed-vs-fresh IoU/depth, and
far-camera no-holes against the teacher. Design, limits, and reproduce commands:
[`docs/clipmap-streaming.md`](docs/clipmap-streaming.md).

### Phase 8 — Dynamic edits at 60 fps (3 weeks)

- Integrate edit BVH invalidation across all levels.
- Dirty old+new AABBs, active-list rebuild, slot retirement.
- Frame-budgeted edit queue; edits queued across frames if necessary.
- Edit stress benchmark; incremental vs full consistency tests.
- **Done:** moving/digging/adding edits at gameplay rate keeps p50 60 fps and converges visually within the budget.

### Phase 9 — Performance and target-scale acceptance (2–3 weeks)

- Profile traversal vs bake vs shading; tune DDA/tree, step safety, cache behavior.
- Atlas capacity/culling/eviction tuning; memory report.
- LOD count/base extent tuning; normal filtering if needed.
- Final 1080p60 p50/p95, memory, and visual review captures.
- **Done:** targets in §9.1 met or explicitly documented with a reduced-scope fallback.

### Phase 10 — Game presentation: simple sun shadows first, richer lighting later

**Current scope (implemented 2026-11-22, opt-in, pending visual review):** a
single hard sun-shadow visibility ray per primary hit, inline in the existing
trace shader. This is the "just march toward the sun
and see if it is occluded" approach: no G-buffer split, no history, no extra
pass, and no AO/GI. It is opt-in and off by default. Details, bias rules, cost,
tests, and the half-res fallback are in
[`docs/sun-shadows-plan.md`](docs/sun-shadows-plan.md).

- **S1:** `Hit.voxel`, `TraceParams.shadow`, `sun_visibility()`, shade change,
  env toggle.
- **S2:** normal/voxel bias, coarse-LOD fade, shadow debug view.
- **S3:** CPU/analytic tests, 720p/1080p measurements, captures, `PERF.md`.
- **Acceptance:** shadows add ≤4 ms p50 at 720p; no flat-surface acne; coarse
  levels fade cleanly; shadows-off output is unchanged.

**Later track (≈6–8 weeks):** AO and one-bounce diffuse GI per
[`docs/shadows-gi-plan.md`](docs/shadows-gi-plan.md) (G-buffer/lighting split,
half-res temporally accumulated shadows, sky AO, quarter-res GI, optional
materials/probes). Do not start it until the simple shadow slice is accepted;
the simple shadow can ship on its own.

- Optional physics/collision mesh as a separate track (Jolt + CPU marching cubes), explicitly not part of the renderer milestone.
- **Done:** the renderer looks presentable for the game prototype without
  regressing the 60 fps target. The 720p shadow measurement is the first
  acceptance target; 1080p shadows need either the Phase 9 primary wins or a
  half-res mask/render scale.

**First world-scale visible slice:** end of Phase 6 (~6–7 weeks from the Phase 5 start): a 2 km, multi-level, field-only render with a free camera. **Playable-feeling slice:** end of Phase 8: camera movement + edits at 60 fps, even if presentation is still clay.

**Not in this plan:** exact refinement as a product path, teacher parity gates, modeling UI/exports, path tracing, physics as a renderer dependency.

---

## 11. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Atlas capacity cannot cover 2 km | Medium | High | Ring ownership, active culling, 1 GB atlas budget, reduce draw distance as documented fallback |
| Clipmap recenter causes too many bakes | High | High | Snap to brick size, hysteresis, edge-only rebake, budget queue, reuse remap |
| Dynamic edit rebuild too slow | High | High | Edit BVH, active lists, dirty old+new AABBs, queue across frames |
| LOD transition cracks/popping | High | Medium | One-brick overlap, boundary tests, debug views, optional dither/fade |
| Thin features disappear in the field | High | Medium | Fine-level resolution policy, conservative bricks, content constraints, documented limits |
| Field normals too faceted | Medium | Medium | Analytic gradient first; filtering/dual-voxel normals if needed |
| Active-list bake cost per brick | Medium | High | Compact lists, interval prefilter, early-out; benchmark against pruned programs |
| Atlas update stalls | Medium | High | Dirty staging, batched copies, retire list, no per-frame readback |
| f32 precision over kilometres | Medium | Medium | Focus/camera-relative coordinates; per-level local origins; f64 CPU checks |
| Camera-following feedback/churn | Medium | Medium | Position-centering with hysteresis; direction only for culling/priority |
| 60 fps target not met on M1 Max | Medium | Medium | Reduced draw distance/resolution tier; document the delta |
| Shadows push 1080p over budget | High | Medium | 720p first; cap the ray and skip backfaces/far pixels; half-res shadow mask fallback; document the delta ([plan](docs/sun-shadows-plan.md)) |
| Coarse-LOD shadows leak or detach | High | Medium | Bias by `voxel_h`, fade/skip above `SDF_SHADOW_FADE_H`, debug view and tests ([plan](docs/sun-shadows-plan.md) §3) |
| Scope creep into modeling/physics | High | High | Non-goals list; defer physics/materials until renderer targets are met |

---

## 12. Decisions and open questions

### Decided

- Field-only rendering is the product path.
- Dynamic SDF edits and camera recentering are both in scope.
- Multi-level clipmaps centered on the camera are the LOD mechanism.
- 1080p60 and a ~2 km draw distance are the primary targets.
- Exact/teacher/dense remain optional debugging oracles, not gates.
- Metal first; wasm/WebGPU remains a compile-only guardrail.

### Open, to settle by measurement

1. **Base extent and level count** for 2 km (settled: 16 m, 9 levels reaching ±2048 m).
2. **Ring vs full nested grids** for V1 — **settled 2026-11-16:** ring is the
   default (69,368 bricks versus 88,133 at `hero_air`, same surface at IoU >
   0.99). Full nested stays as a selectable debugging mode.
3. **Atlas size/format** (512³ R8 vs 1024³ R8; 1 GB cap).
4. **Brick size** (8³ vs smaller near-field bricks).
5. **Active-list evaluator vs pruned-program evaluator** after Phase 5 measurements.
6. **Normal filtering** (raw analytic gradient vs dual-voxel/filtered).
7. **Physics timing** and whether collision is needed for the first game slice.
8. **Shading scope** for the first playable slice (clay vs simple materials).
9. **Sun shadow scope:** the current plan is one hard visibility ray per hit,
   inline in the trace, off by default. Soft shadows, half-res masks, AO, and GI
   are follow-ups. See [`docs/sun-shadows-plan.md`](docs/sun-shadows-plan.md);
   the later AO/GI track is in
   [`docs/shadows-gi-plan.md`](docs/shadows-gi-plan.md) §13.
10. **GPU-side brick classification** for the edit and sprint paths: delete the
    CPU occupancy/active-list term and encode classify → compact → slot → bake
    → atlas copy in one submission. Proposed design, measured cost model, and
    phased gates are in
    [`docs/gpu-brick-classification.md`](docs/gpu-brick-classification.md).
    Implemented on `feat/gpu-brick-classification` behind `SDF_GPU_CLASSIFY`
    (`off` by default); §13 of that document records the deviations and the
    measured cost. The sprint gate decides whether it replaces the CPU planner
    or only the edit lane.

No open question blocks Phase 5; the baseline assumes the recommended defaults.

---

## 13. References

**Project documents:** [PLAN.md](PLAN.md) · [clipmap design and Phase 6 results](docs/clipmap.md) · [simple sun shadows plan](docs/sun-shadows-plan.md) · [shadows/GI plan](docs/shadows-gi-plan.md) · [GPU brick classification](docs/gpu-brick-classification.md) · [research notes](research/notes.md) · [Turitzin transcript](research/turitzin-dynamic-sdf-engine-video.md) · [brickmap design](docs/brickmap-design.md) · [portability contract](WEB_PORTABILITY.md) · [performance log](PERF.md)

**Video and production systems**

- Mike Turitzin, “I’m making a game engine based on dynamic signed distance fields (SDFs)”, 2026: <https://www.youtube.com/watch?v=il-TXbn5iMA>
- AMD FidelityFX Brixelizer — sparse SDF bricks, cascades, AABB trees, invalidation: <https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v1.1.0/docs/techniques/brixelizer.md>
- AMD GDC 2024, Brixelizer GI — 64³ cascades, 8³ bricks, R8 atlas: <https://gpuopen.com/gdc-presentations/2024/GDC2024_GI_with_AMD_FidelityFX_Brixelizer.pdf>
- Alex Evans, “Learning from Failure” (Dreams), 2015 — 54k primitives in 0.227 s, 8³ bricks, sparse octree: <https://www.realtimerendering.com/advances/s2015/AlexEvans_SIGGRAPH-2015-sml.pdf>
- Unreal Engine 5, Mesh Distance Fields — camera-centered clipmaps, local updates: <https://dev.epicgames.com/documentation/en-us/unreal-engine/mesh-distance-fields-in-unreal-engine>
- Losasso & Hoppe, “Geometry Clipmaps”, 2004 — nested terrain grids centered on the viewer.

**Papers and techniques**

- H. Hansson-Söderlund, A. Evans, T. Akenine-Möller, “Ray Tracing of Signed Distance Function Grids”, JCGT 11(3), 2022 — GST/SVS/SBS/SVO, analytic cubic intersection, 8³ bricks: <https://jcgt.org/published/0011/03/06/>
- H. Hansson-Söderlund, T. Akenine-Möller, “Tight Bounding Boxes for Voxels and Bricks in a Signed Distance Field Ray Tracer”, Eurographics 2023 — 20–31% frame-time reduction: <https://diglib.eg.org/server/api/core/bitstreams/8c12f464-edb1-426c-bb60-f740aca7d876/content>
- A. Knoll et al., “Fast and Robust Ray Tracing of General Implicits on the GPU” — interval/affine arithmetic: <http://www.sci.utah.edu/~knolla/cgrtia-tr.pdf>
- J. C. Hart, “Sphere Tracing”, 1996.
- B. Keinert et al., “Enhanced Sphere Tracing”, 2014.
- E. Galin et al., “Segment Tracing”, 2020.
- A. Aaltonen, “GPU-Based Clay Simulation and Ray-Tracing Tech in Claybook”, GDC 2018.
- K. Museth, OpenVDB — sparse voxel tree with 8³ leaf bricks.

**Terminology note**

“Brick map” also refers to RenderMan’s point-based 3D texture cache (Christensen & Batali, 2004), unrelated to SDF brick grids. In this document, “brickmap” means a sparse grid of 8³ signed-distance bricks.

---

## Appendix A — Data layouts

### A.1 Level descriptor

```rust
struct LevelDesc {
    level: u32,
    extent: f32,        // world-space cube size
    cell_size: f32,     // extent / (7 * grid)
    brick_size: f32,    // 7 * cell_size
    origin: [f32; 3],   // snapped to brick_size
    grid: u32,          // 64
    map_offset: u32,    // into the packed pointer-grid buffer
    tree_offset: u32,
}
```

### A.2 Brick metadata

```rust
struct BrickMeta {
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    scale: f32,       // R8 normalization
    flags: u32,       // EMPTY | SURFACE | UNCERTAIN
}
```

32 bytes. The slot is the array index; the level is implied by the pointer grid that references the slot. Keep per-level debug/statistics in a separate buffer rather than growing the hot metadata.

### A.3 Edit node

```rust
struct Edit {
    id: u32,
    op: u8,              // union, subtract, smooth_union, ...
    blend: f32,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    version: u32,
}
```

### A.4 Brick sample addressing

```
slot -> atlas brick origin (bx, by, bz)
brick cell (cx, cy, cz) -> world origin = level.origin + (cx, cy, cz) * 7 * cell_size
local sample (i,j,k) in [0,8)^3 -> world = brick_origin + (i,j,k) * cell_size
atlas texel = (bx*8 + i, by*8 + j, bz*8 + k)
```

A brick covers `7³` cells; the 8th sample is the duplicated boundary.

### A.5 Tape instruction

```rust
#[repr(C)]
struct Instr {
    op: u16,
    dst: u16,
    a: u16,
    b: u16,
}
```

Keep the packed two-`u32` form for GPU uploads (see `sdf-gpu::pack_instr`).

---

## Appendix B — Pseudocode

### B.1 Bake one brick with active edits

```wgsl
@compute @workgroup_size(4, 4, 4)
fn bake_brick(@builtin(global_invocation_id) gid: vec3<u32>) {
    let brick = gid.z;
    if (brick >= dirty_count) { return; }

    let meta = dirty_meta[brick];
    let active = active_edits[meta.active_offset .. meta.active_offset + meta.active_count];
    let base = brick_origin(meta);

    var d: array<f32, 512>;
    for (var i: u32 = 0u; i < 512u; i++) {
        let c = corner_offset(i);
        let p = base + vec3<f32>(c) * meta.cell_size;
        d[i] = eval_active_edits(active, p);
    }

    // reduce min/max -> R8 scale; quantize; write dirty staging; write meta
}
```

### B.2 Clipmap traversal

```wgsl
fn trace(ray: Ray) -> Hit {
    var t = ray.tmin;
    for (var level = finest; level <= coarsest; level++) {
        let interval = clip_to_owned_shell(ray, level, t);
        if (interval.empty) { continue; }
        let hit = march_level(ray, level, interval);
        if (hit.valid) { return shade_field_hit(hit); }
        t = interval.exit;
    }
    return MISS;
}
```

`march_level` walks the level’s pointer grid (DDA or tree), then sphere-traces the trilinear field inside each brick. No exact tape eval.

### B.3 Recenter

```rust
fn recenter(camera: Camera) {
    let focus = camera.eye; // or eye + forward * bias
    for level in levels {
        let new_origin = snap(focus - level.extent / 2.0, level.brick_size);
        if (new_origin != level.origin) {
            level.shift_map_window(new_origin); // remap, do not rebake inside
            mark_entering_edge_bricks_dirty(level);
            retire_leaving_edge_bricks(level);
        }
    }
}
```

### B.4 Edit update

```rust
fn on_edit(edit: EditId, old_aabb: Aabb, new_aabb: Aabb) {
    let dirty_region = old_aabb.union(new_aabb).expand(edit.margin());
    for level in levels {
        let bricks = level.query(dirty_region);
        for brick in bricks {
            rebuild_active_list(brick);
            enqueue_bake(brick);
        }
    }
    // publish after bake; old slots retire after 2 frames
}
```

---

## Appendix C — Benchmarks and test scenes

| Scene | Contents | Pass criteria |
|---|---|---|
| `large_world_2km` | ~1500 ordered edits: terrain, caves, 400 structures, thin band, rocks; 2 km draw; 6 camera poses ([spec](docs/large-world-scene.md)) | 1080p60; no holes; memory within budget |
| `clipmap_flythrough` | Scripted camera path through all levels | p95 ≤20 ms; no recenter holes |
| `edit_stress` | 10k edits, moving/digging/adding | 60 fps p50; edits converge |
| `lod_boundary` | Camera crossing level transitions | No cracks; visual review |
| `thin_features` | Railings/shells near and far | Feature visible within documented resolution |
| `compact_oracle` | Existing golden scenes at low res | Field-only render visually sane vs teacher/dense |
| `edit_sequence` | Random edits + reverts | Incremental == full within tolerance |

---

## Appendix D — Migration notes from the current renderer

The current code is a good single-cascade prototype. The migration order that minimizes rework:

1. Add explicit domains to `sdf-core::brickmap` so a cascade can be built at an arbitrary origin/extent. Keep the scene-AABB path for the existing tests.
2. Move pointer grids from per-renderer textures to a packed buffer with per-level offsets; make atlas allocation global.
3. Add the edit BVH and active lists; benchmark the bake path before adding clipmaps.
4. Implement two levels first, full nested, with a simple composite pass. Validate near/far surfaces and level transitions.
5. Add ring ownership once the two-level version is visually correct.
6. Add camera recenter before dynamic edits; they are independent dirty-region paths.
7. Add edit updates, then tune the frame budget.
8. Only then work on normals, shading, and AA.

The exact brickmap mode and teacher remain available behind debug flags, but their tests should not block the new path. Keep the CPU oracle for pointwise checks and the low-res teacher for visual sanity.

---

## Appendix E — Portability guardrail

Apple Silicon/Metal is the verification target. The core stays wasm/WebGPU-clean per [`WEB_PORTABILITY.md`](WEB_PORTABILITY.md):

- No native-only APIs in `sdf-core`.
- WGSL only; no hardware ray tracing in the primary path.
- Baseline WebGPU limits: no bindless, push constants, subgroups, f16, or 64-bit atomics.
- The atlas and buffer paths must split at 128 MiB bindings.

This is a guardrail, not a v1 verification tier. Do not let web portability slow down the Metal renderer.
