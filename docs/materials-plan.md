# Materials: opaque PBR, smooth blending, and opacity

**Status:** implemented 2026-12-14 for opaque per-edit materials; opacity is
deferred. The implementation followed the slices below with the storage and
invalidation deviations recorded in [§12](#12-implementation-status-2026-12-14).

**Scope:** per-edit surface materials with albedo, metalness, and roughness, whose
attributes blend wherever the geometry smooth-unions. Opacity is investigated
separately in [§8](#8-opacitytransparency-investigation); it is not part of the
initial implementation.

The browser clipmap (`sdf-web`, which shares its renderer with the native
clipmap) is the product path and the target for this work. The CPU reference
gets the same material fold for testing. Other debug backends only get materials
if they use a per-edit fold; the pruned-tape paths stay on their current shading.

---

## 0. TL;DR

- Attach an optional material to each **edit**, in a scene-level material
  palette. An edit is normally one primitive; a CSG subtree kept as one edit
  shares one material.
- Carry a **material coverage** with the scalar field. Union/smooth-union edits
  with a material update coverage using the **same field-difference weight the
  geometry uses**:
  `w = clamp(0.5 + 0.5 * (accumulated_distance - edit_distance) / k, 0, 1)`.
  Hard unions select; smooth unions blend. Subtract and intersect (including
  their smooth variants) keep the accumulated material.
- An edit without a material *inherits* the accumulated material. The base clay
  or existing world-space `MaterialRegion` paint only shows where coverage is
  zero. This is what makes a material fade into the current scene material at a
  smooth-union seam, including the scene's paint, while an added un-materialed
  brush still inherits the material already around it.
- Bake the coverage and material at **brick corners** during the existing
  per-edit fold. Uniform bricks need only a palette ID; only bricks whose
  coverage or material varies need a per-corner material record sampled by the
  trace alongside the field and normals. There is no per-hit CSG evaluation.
- Add metallic-roughness shading: direct sun specular (GGX) plus a procedural
  environment reflection. Without an environment term, metalness/roughness do
  not produce a usable look. Screen-space reflections and GI are out of scope.
- Scenes with no explicit materials keep the current shading path and output
  unchanged. In a scene with materials, the un-materialed base also uses the new
  shading so that blends are continuous.
- **Rough size: 10–16 focused implementation days (about 2–3 weeks with review,
  browser measurements, and polish).** First visible uniform-material demo:
  about 4–6 days. The main schedule risk is the lifecycle of the sparse
  material records.
- **Opacity is a separate, larger renderer change.** It needs multi-hit
  traversal, a way to see opaque geometry enclosed by a transparent volume, and
  transmittance for shadows. The current single scalar field can hide enclosed
  geometry entirely. See [§8](#8-opacitytransparency-investigation).

---

## 1. What exists today

| Fact | Consequence for materials |
|---|---|
| The world is an ordered edit list; `Edit` is `{ id, op, node, aabb }` and `EditOp::fold` reduces it to one scalar ([`edit.rs`](../crates/sdf-core/src/edit.rs)). | The edit list is the right place to attach a material, and every smooth blend weight exists only during the fold. |
| Bricks are 8³ R8 (512 B) containing only distance; the 512³ atlas is 128 MiB. A second 512³ RGBA8 atlas holds per-corner normals (512 MiB) and its alpha channel is unused. | The scalar field cannot be reconstructed into a material at the hit. Material data needs its own storage, and browser memory is the constraint to design against. |
| The clipmap bake evaluates each active edit's distance in a fold (modes 1, 3, and 4 in [`clipmap_bake.wgsl`](../crates/sdf-gpu/src/clipmap_bake.wgsl)); pruned-tape and global-tape modes compile the whole field and lose edit identity. | A material fold can piggyback on the per-edit folds at almost no extra tape evaluations. Pruned/global tape modes cannot produce smooth material blends without falling back to a fold. |
| `MaterialRegion` ([`material.rs`](../crates/sdf-core/src/material.rs)) is world-space albedo paint evaluated at the shaded hit. It has no metalness/roughness/opacity and is not tied to edits. Cake World depends on it. | That system stays as the base albedo layer. It cannot supply the coupling between a primitive's material and a geometric smooth blend. |
| The clipmap trace is single-hit: it finds the first zero crossing, then `shade(hit)` writes final display color. It already uses all four available storage textures (`output`, `depth`, `normal`, `counters`). | Material lookup must fit in buffers or sampled textures. Opacity would change traversal, not just data layout. |
| Shading is albedo times a diffuse lighting term ([`material.wgsl`](../crates/sdf-gpu/src/material.wgsl)); there is no specular model. | Metalness/roughness requires a real BRDF and an environment/sky reflection approximation. |
| Sphere actors are smooth-unioned into the terrain and already compute a field-difference weight to mix normals and color ([`clipmap_trace.wgsl`](../crates/sdf-gpu/src/clipmap_trace.wgsl), `sample_normal_brick`). | There is a tested precedent for the material blend weight. Use the same convention. |

---

## 2. Material model and blend semantics

### 2.1 Data model

Add a scene-level material palette and an optional material ID on each edit:

```rust
struct Material {
    albedo: [u8; 3],   // sRGB
    metalness: f32,    // 0..1
    roughness: f32,    // 0..1
    opacity: f32,      // 0..1, carried now, not rendered in this milestone
}

struct Edit {
    id: EditId,
    op: EditOp,
    node: Node,
    aabb: Aabb,
    material: Option<MaterialId>,
}
```

- Materials are immutable palette entries referenced by ID. The palette is
  uploaded to bake and trace once per revision; it is not one uniform struct per
  edit. Pick a bounded palette size and reject overflow explicitly, like the
  current 200-region limit, rather than dropping materials.
- Missing material means **inherit**, not "default clay". A newly stamped smooth
  union with no material does not erase or fade the material already there.
- One material per edit. An edit that survives flattening as a multi-primitive
  CSG subtree shares one material. Per-primitive materials inside an
  unflattenable subtree would need attribute evaluation inside the subtree, a
  separate and larger change. This covers the important case: the edit that
  smooth-unions a primitive into the scene.
- `MaterialRegion` paint remains the base appearance. Per-edit material
  properties apply on top of it where coverage is nonzero. Extending the paint
  volumes with metalness/roughness is an optional follow-up; they still will not
  blend with geometry.

### 2.2 Coverage and the fold

At each world point, the material state is:

- `coverage` — how much of the surface uses explicit edit material, 0..1;
- `material` — the normalized mixture of explicit materials, only meaningful
  when coverage is nonzero.

The field and material accumulators start together at the base edit. An edit
with no material leaves the material state unchanged. An edit with material
contributes coverage 1 and that material.

| Operator | Material update |
|---|---|
| `Union` | Where the edit's surface wins, replace the state with coverage 1 and the edit material. Otherwise leave it. |
| `SmoothUnion { k }` | If the edit has a material, let `w` be the field-difference weight below. `coverage' = mix(coverage, 1, w)` and the explicit material is the weighted blend of the old explicit material and the edit material. If the edit has no material, unchanged. |
| `Subtract`, `SmoothSubtract` | Geometry only; material unchanged. A cutter's material is not deposited on the cut surface. |
| `Intersect`, `SmoothIntersect` | Geometry only; material unchanged. Clipping exposes the material already accumulated rather than switching to the clip's material. |

For a smooth union with accumulated field `a`, new edit field `d`, and blend
radius `k > 0`:

```text
w = clamp(0.5 + 0.5 * (a - d) / k, 0, 1)
```

`w` is 0 where the accumulated surface clearly dominates and 1 where the new
edit dominates. This is the same linear field-difference weight used for the
sphere-actor normal/color blend, not a distance to a material boundary.

The normalized mixture for explicit-material blending is the convex combination
with weights `(1 - w) * coverage` and `w`. At shading time the final properties
are:

```text
albedo    = mix(base_albedo, material.albedo, coverage)
metalness = coverage * material.metalness
roughness = mix(1, material.roughness, coverage)
```

`base_albedo` is the existing `MaterialRegion` paint at the hit, or the clay base
where there is no paint. The base has metalness 0 and roughness 1.

Consequences worth keeping in mind:

- A metal sphere smooth-unioned into unpainted clay has coverage 0 on the clay
  side, ramping to 1 across the geometric blend. Its albedo, metalness, and
  roughness all transition with the shape.
- A metal sphere smooth-unioned into another material blends between the two
  explicit materials; coverage stays 1.
- A smooth-union brush with no material keeps whatever material the scene had.
- Hard unions have a hard material boundary (as reconstructed at brick
  resolution), because their w is a step.
- Material boundaries are tied to the edit fold, so moving or reordering an edit
  moves the material with the geometry.

---

## 3. Where the material is evaluated: bake, not shade

Three options:

| Approach | Verdict |
|---|---|
| Resolve material at the hit from the edit list, as [PLAN §4.6](../PLAN.md) suggested for hard per-edit IDs. | Rejected for smooth blending. The trace would need a tape interpreter/active edit lists per pixel to recover the two operands of every smooth union. The hit is from the lossy interpolated field while the weights would come from exact fields, so they can disagree at seams. |
| Bake full material properties at every brick corner, always. | Too much memory: five or more bytes per corner at 512³ is several hundred MiB on top of the 512 MiB normal atlas. |
| **Bake the material fold at brick corners; store only mixed bricks per-corner.** | Recommended. It uses the same fold and the same weights as the field, needs no per-hit geometric evaluation, and its memory scales with material boundaries rather than the whole atlas. |

The fold already evaluates each active edit's distance when baking. Extending it
to carry coverage/material adds a few arithmetic operations per reference, not
additional tape evaluations.

Implementation notes:

- Extend the active-edit fold used by the clipmap bake (initial/streaming
  classifier folds) and the CPU `EditList` evaluator. Pruned-tape and global-tape
  modes, and the brickmap/dense/teacher backends, do not retain edit identity;
  leave them on legacy shading or make them fall back to the active fold when a
  scene has materials. Do not let a material silently disappear through one of
  those paths.
- The active-list pruning rules must remain valid for material: an edit omitted
  because it cannot affect the scalar field in a brick must also have zero
  material weight there. The existing blend-expanded bounds should guarantee
  this; add a test rather than assume it, including the smooth blend margin.
- The material state is baked at every corner, not only near surfaces, because
  the hit interpolates across cells. This is fine for the same reason the scalar
  field is.

---

## 4. Storage and sampling

### 4.1 Simple bricks

If every corner in a brick has coverage 0, the brick has no material. If every
corner has coverage 1 with the same palette material, the brick stores that
material ID in its per-brick metadata. Most bricks are one of these two cases.

### 4.2 Mixed bricks

A brick is **mixed** if coverage varies, or if coverage is 1 but the explicit
material is not a single palette entry across all corners. Store a per-corner
record for it:

- 8³ corners, the same corners as the field/normal bricks.
- Per corner: coverage (u8), albedo RGB (sRGB u8), metalness (u8), roughness
  (u8), and a reserved opacity byte/padding. Eight bytes per corner = 4 KiB per
  mixed brick.
- The record is allocated and retired with the brick. Reuse the atlas-style
  slot/retire discipline so a record still read by an in-flight frame is never
  overwritten, and publish it atomically with the brick.

The trace samples the record with the same cell coordinates and trilinear
weights it uses for the field. A simple brick is a palette lookup; a mixed brick
loads eight material corners. Sampled sRGB values are converted to linear in the
shader, as the existing material regions are.

### 4.3 Memory and limits

- Distance atlas at 512³: 128 MiB (8³ R8 bricks, 512 B each).
- Normal atlas at 512³: 512 MiB. Its alpha byte is currently unused.
- A mixed material record: 4 KiB. With ~100k resident bricks, 1% mixed is about
  4 MiB and 10% mixed is about 40 MiB. Records exist only where material
  coverage varies, which is a subset of bricks near material seams.
- The palette and per-brick material metadata are small compared with these.

Set a browser memory budget before enabling mixed records by default. If the
mixed fraction or record allocation exceeds it, degrade explicitly rather than
corrupting output — for example, sample material at 4³ corners per brick
(512 B per brick), or use the normal atlas's spare alpha for a single coverage
weight in material-to-base blends. The atlas-full policy in the project is to
fail visibly, not to drop bricks; follow it.

Two binding constraints to check in the implementation:

- The trace already uses four storage textures. Material records must be a
  storage buffer or a sampled texture, not a fifth storage texture.
- The clipmap bake uses seven storage buffers, against a WebGPU minimum maximum
  of eight. That leaves room for one new storage binding but not two: put the
  material palette in a uniform and the records in one new binding, and count
  bindings before adding more.

---

## 5. Metalness/roughness shading

Adding the two parameters without changing the lighting would produce almost no
visible difference. The shading model needs a metallic-roughness split:

- `F0 = mix(vec3(0.04), albedo, metalness)`; diffuse albedo is
  `albedo * (1 - metalness)`.
- Direct sun: Lambert diffuse plus a GGX specular lobe with roughness mapped to
  the distribution width, multiplied by the existing sun visibility from the
  shadow ray. Keep the current sun shadow behavior; no translucent shadows.
- Ambient: keep the existing sky/ambient diffuse approximation.
- Environment specular: sample the procedural sky/studio environment in the
  reflected view direction, with roughness blending the reflection toward the
  ambient/irradiance answer. This gives metals a directional sky response and
  distinguishes rough from smooth surfaces.
- Clipmap already has `daylight_sky` and `studio_background` in
  [`clipmap_trace.wgsl`](../crates/sdf-gpu/src/clipmap_trace.wgsl). The CPU
  reference and the other backends need at least a flat-sky equivalent. Use a
  shared shading helper where practical so CPU/GPU parity tests stay meaningful.
- Do not add a reflection ray, screen-space reflections, or GI in this slice. A
  metal will reflect the procedural sky, sun, and ambient, not nearby geometry.
  This is the main visual limitation and should be called out in captures/docs.
  One optional reflection ray for low-roughness metals is a later feature with
  its own performance cost.

Fast path and defaults:

- A scene with no explicit materials keeps the current shading code and output
  exactly. This protects existing scenes, captures, and browser performance.
- A scene with any explicit material uses PBR for its un-materialed base too
  (base albedo from paint/clay, metalness 0, roughness 1) so that a smooth blend
  into the base has no shading-model seam. This is a visible change for the
  previously clay/painted pixels in such a scene; tune the base constants
  against the old wash and update captures deliberately.
- Existing `MaterialRegion` paint continues to supply base albedo. If its shells
  should have their own roughness/metalness later, that is a shading-time
  extension to the region palette, not part of the geometric blend work.

---

## 6. Authoring, edits, and invalidation

- Add `material` to `Edit`, `EditSpec` ([`animation_state.rs`](../crates/sdf-core/src/animation_state.rs)),
  and the edit-worker command path so a material choice survives the browser
  edit planner, undo/redo, and revision freezing.
- The minimal authoring surface is a material picker for newly added edits
  (presets such as clay, matte, brushed metal, polished metal) plus an "inherit"
  default. Subtract and smooth-subtract tools ignore their own material by
  definition. Editing the material of an existing edit can wait or be done as a
  replace command.
- Material identity must be part of change detection. Geometry cache keys use
  node content hashes today; brick contents will now also depend on the material
  and palette version. Add both to the cache/hash identity and add a regression
  test that changing a material without changing a sphere's geometry rebakes the
  affected bricks. Treat a palette-entry edit as invalidating every brick that
  references it; the simplest first version is immutable palette entries and
  new IDs, but the invalidation path must exist.
- Geometry edits continue to use the existing dirty-brick streaming path. A
  materialized primitive's material influence is confined to the edit's
  blend-expanded AABB, so no new spatial acceleration is needed. Material data
  is published with the brick transaction.
- Add a materials showcase scene (a metal sphere smooth-unioned into clay, a
  rough/smooth pair, a hard union) and a browser URL parameter for it. Keep Cake
  World's paint output intact; if it gains a materialized brush, only that
  region uses coverage/material.

---

## 7. Non-goals for the first implementation

- Textures, procedural material graphs, emission, normal maps, anisotropy,
  clearcoat, subsurface scattering.
- Per-primitive materials inside non-flattenable CSG subtrees.
- Material changes through the pruned-tape/global-tape debug backends.
- Screen-space reflections, GI, or reflected geometry in metals.
- Opacity/transparency. The `opacity` field can exist in the model now, but the
  renderer ignores it until the separate work below is accepted.

---

## 8. Opacity/transparency investigation

**Recommendation: do not include opacity in this milestone.** It is not an
additional material parameter; it changes visibility. A bounded prototype is
possible, but the useful feature is substantially harder than all of the opaque
material work.

### 8.1 Why it is hard here

1. **The trace is single-hit.** `trace()` returns the first surface and the
   shader writes final color. A transparent surface requires shading the layer
   behind it and compositing. That means finding further hits along the ray,
   preserving order, and terminating with a layer/ray budget. The current trace
   also handles LOD handoff, fine-detail patches, sphere actors, and the cut
   pipe; every secondary hit has to behave correctly through those or the
   feature must be restricted to avoid them.
2. **A transparent volume hides opaque geometry inside it in the scalar field.**
   The baked field is one union. If transparent sphere B encloses opaque sphere
   C, the field near C's surface is `min(B, C)`; B is negative inside its own
   volume, so the zero crossing of C disappears. No amount of shading at the
   first hit can recover C. This is a representation limit, not an alpha-channel
   oversight. Geometry merely *behind* B can be reached after exiting B; geometry
   inside B cannot.
3. **Transparency interacts badly with CSG and smooth blending.** An edit list
   is an ordered field, not a list of independent objects. Excluding a
   transparent edit from the field to see what is behind it changes the smoothed
   geometry around it. If a transparent primitive is smooth-unioned with an
   opaque one, the geometric fillet and the material's coverage blend produce a
   single surface with blended opacity — there is no well-defined "inside" to
   pass through. Opacity can be blended in the material fold, but the resulting
   geometry and traversal semantics still need a decision.
4. **Shadows are binary.** A transparent object blocks the sun in the shadow
   ray unless the shadow path is taught to accumulate transmittance, with the
   same multi-hit and hidden-geometry problems. Simply ignoring transparent
   objects in shadows is a visible approximation.
5. **There is no color/depth target to composite against.** The trace writes the
   display texture directly. Screen-space refraction or a background pass would
   need a G-buffer/color target and a second pass, which the current renderer
   does not have. The future G-buffer direction in
   [`shadows-gi-plan.md`](shadows-gi-plan.md) is not implemented.

### 8.2 Options and rough costs

| Option | What it buys | Limits | Rough effort |
|---|---|---|---|
| Alpha continuation in the same field. At a hit with opacity < 1, accumulate transmittance and continue the ray, handling entry/exit through the transparent volume. | True see-through for a transparent object with nothing opaque inside it; transparent window in front of terrain; tinted opaque walls. No extra render target. | Opaque geometry enclosed by the transparent volume is still invisible. Exit/inside traversal must be added to the hottest, most complex shader path. Smooth-union transparency semantics are approximate. Shadow handling needs separate work. | **Spike 2–4 days** for isolated hard-union transparent primitives with no enclosed opaque geometry, no refraction, and a simple shadow decision. **Shipping-quality constrained version: roughly 2–4 weeks.** |
| Separate transparent field/pass. Bake opaque and transparent geometry separately; trace the opaque scene to a color target, then trace transparent objects and composite/refract over it. | Correctly shows opaque geometry inside transparent objects, as long as the edits can be separated. Opens the door to screen-space refraction and better glass. | Requires a second baked field or edit partition, extra atlas/bake/streaming/invalidation, a color target, ordering among transparent layers, and restrictions on transparent edits (practically: isolated top-level hard unions, not cutters or smooth-blend participants). This conflicts directly with smooth material blending for transparent primitives. | **Roughly 4–8+ weeks** and a new pass architecture; not a material-change milestone. |
| Stochastic transparency/temporal accumulation. | Potentially blends multiple layers without sorting. | Needs multi-hit visibility, temporal history, reprojection, and denoising; the renderer has no temporal pipeline. Noisy and expensive. | Larger than the continuation option; not recommended now. |
| Screen-space/art fake (alpha-blend the shaded surface over the sky or a stale background). | Cheap ghosting. | Does not show real geometry behind the surface; breaks when the camera moves. Not a transparent material. | Not recommended beyond an explicit art effect. |

The separate-field option is also the only one that would make **general**
transparency (correct hidden layers) plausible. It still does not make
transparency through arbitrary ordered CSG/smooth-blended geometry meaningful
without further constraints. Refraction, absorption/thickness, and Fresnel would
be additional shading work on top of either real option.

Binary alpha-test/cutout does not avoid this either: deciding that a surface is
cut out means continuing the ray to the next surface, so the same traversal and
hidden-geometry limits apply. Opacity is a visibility feature, not a parameter
that shading can consume on its own.

### 8.3 Suggested next step for opacity

First finish opaque materials; they establish the per-hit material data and the
PBR shading that opacity would reuse. If transparency is wanted, timebox a
2–4 day continuation spike on a non-enclosing transparent primitive with a hard
union only, straight-through alpha (no refraction), and no transparent smooth
blends. Record a capture and the added trace cost. If the result is useful,
decide between restricting transparency to isolated primitives (continuation
path) or investing in a separate transparent field/pass. Do not start with
refraction or transparent CSG.

---

## 9. Implementation slices and estimates

The estimates assume one focused engineer, the existing browser measurement
setup, and no surprise in the mixed-record lifecycle. They are implementation
days, not elapsed calendar days.

| Slice | Work | Exit criteria | Estimate |
|---|---|---|---|
| 0. Semantics/API | Confirm the blend rules, the inherit rule, and the material palette ownership; add material to the edit/session worker data. | One written decision record; edits can carry a material without changing the field. | 0.5–1 day |
| 1. Core fold and oracle | Add the material fold to `EditList`, the CPU reference, hashing/tests. | CPU tests cover smooth-union coverage, inherit, hard union, subtract/intersect, and palette validation. | 1–2 days |
| 2. Clipmap PBR with uniform materials | Material palette upload, per-brick simple IDs, metallic-roughness shading, zero-material fast path. | A uniform metal sphere renders with sun/environment response; scenes without materials are unchanged. | 2–3 days |
| 3. Smooth blending bake | Material fold in the clipmap active-edit folds; mixed records, allocator/lifecycle, trace sampling. | Metal smooth-unioned into clay has a material ramp matching the geometric blend; hard seams and clipping behave per §2; record retirement is correct. | 3–5 days |
| 4. Authoring and invalidation | Material picker for new edits, worker plumbing, hashes/cache keys, dirtying tests, showcase scene. | A browser brush can add a materialized primitive with smooth blending; material-only changes invalidate the right bricks. | 2–3 days |
| 5. Validation | CPU/GPU material checks, captures, browser 720p timing/memory, docs and status update. | Measurements are in the plan/docs; no-material regressions are clean; the browser memory budget is reported. | 1–2 days |

**First visible slice:** slices 0–2, roughly **4–6 days**.
**Opaque feature complete:** slices 0–5, roughly **10–16 focused days**.
The five-day upper end for slice 3 and the 2–4 week opacity spike are the two
largest schedule unknowns.

---

## 10. Validation

Add tests before tuning the look:

- **Fold semantics (CPU):** coverage equals the smooth weight when blending into
  an unmaterialed base; explicit-material blends are convex; hard union selects;
  subtract/intersect and their smooth variants leave material unchanged;
  unmaterialed unions inherit; clipping after a materialized primitive preserves
  its material.
- **Bake/oracle parity:** evaluate material at brick corners on CPU and compare
  the GPU fold for a scene with each operator. Verify that an active-list edit
  pruned from a brick has zero material weight at all of that brick's corners.
- **No-material regression:** existing golden scenes, Cake World paint, and the
  zero-material fast path are unchanged (pixel-for-pixel where the old path is
  used). Updated captures must be deliberate and limited to materialized scenes.
- **Rendering:** hard-union material edge at brick resolution; smooth-union
  transition width scales with `k` and has no hard seam; metalness and roughness
  visibly change the highlight/environment response; a material smooth-blended
  into a painted region picks up the paint where coverage falls to zero.
- **Streaming/edits:** adding a materialized edit rebakes the same bricks as a
  geometry edit but produces new material data; material-only replacement
  invalidates the affected bricks; records are not overwritten while in flight;
  a renderer switching scenes drops old records.
- **Browser:** 720p `hero_eye`-style measurements for trace ms, bake ms, edit
  latency, and memory with a representative materialized scene. Report the mixed
  brick fraction and record memory in the HUD/docs, as the normal-atlas source is
  reported today. The material path must not change the no-material baseline.

---

## 11. Risks and open decisions

| Decision / risk | Recommendation | Revisit if |
|---|---|---|
| Material on edits vs. inside CSG subtrees | Per-edit first. | A real scene needs several materials inside a smooth CSG subtree that cannot flatten to edits. |
| Smooth subtract/intersect material behavior | Keep the accumulated material; ignore cutter/clip material. | Users expect a cutter to coat or clip surfaces with its own material; add an explicit operation/flag rather than changing default semantics. |
| Paint-region compatibility | Paint is base albedo; coverage blends into it; per-edit material wins where coverage is 1. | Cake World needs PBR paint or painted materials to blend with geometry. |
| Memory of mixed records | Sparse per-corner records, budgeted, with a half-resolution fallback. | Material seams are everywhere, mixed records exceed the browser budget, or the record allocator makes streaming too complex. |
| Default shading change | No-material scenes stay legacy; materialized scenes use PBR for the base as well. | The base wash change is too visible; then make the PBR clay constants match the legacy wash more closely or gate the feature. |
| Environment quality | Procedural sky/studio only; no scene reflections. | Metals look wrong without nearby reflected geometry; then consider an optional reflection ray or a screen-space pass. |
| Opacity | Separate project; no implementation now. | A constrained see-through effect is required and the 2–4 day spike passes. |
| Main implementation risk | Sparse record allocation/publishing in streaming transactions. Prototype and measure slice 3 before committing to the UI polish in slice 4. | The allocator/lifecycle cost exceeds the estimate; fall back to the simpler normal-alpha coverage path for single-material blends. |


---

## 12. Implementation status (2026-12-14)

Implemented in the clipmap renderer used by the browser and native viewer, and
in the CPU material fold. Opacity is carried in `Material` but no renderer path
reads it; the field remains reserved for the deferred transparency work.

### What shipped

- **Core model.** `Material`, `MaterialId`, `MaterialBlend`, and
  `MaterialSurface` in [`material.rs`](../crates/sdf-core/src/material.rs).
  `EditList` owns a material palette; `Edit::{material}` and
  `EditSession::{add_material, add_with_material, replace_material}` carry it
  through composition, freezing, undo/redo, and `EditSpec` animation state.
  `EditList::eval_material` is the CPU oracle for the same fold (hard union
  replaces, smooth union blends with the field-difference weight, subtract and
  intersect preserve the accumulated material).
- **GPU bake.** The per-edit fold functions in
  [`clipmap_bake.wgsl`](../crates/sdf-gpu/src/clipmap_bake.wgsl) (modes 1, 3,
  and 4) evaluate coverage-weighted material sums at 4³ material samples per
  brick. The per-edit material id rides in `GpuTapeInfo`; the palette is a
  uniform binding. The CPU/GPU corner parity test covers a smooth-union blend
  brick.
- **GPU storage — the half-resolution fallback, not sparse mixed bricks.**
  Every brick has a 4³ material sample block stored in two RGBA8 3D textures at
  half the distance-atlas side. The first stores sRGB coverage-weighted albedo
  sum and coverage; the second stores coverage-weighted metalness, roughness,
  and reserved opacity. The trace samples the same brick coordinates and
  trilinear weights as the field. The half-resolution fallback from §4.3 was
  chosen over the sparse mixed-brick record design: it avoids a second record
  allocator and per-brick record lifecycle inside streaming transactions. The
  uniform-brick palette-id optimization is not implemented; all bricks carry
  samples. Coincident-lattice alias copies copy the material records through
  scratch along with normals, so aliased fixed-fallback bricks stay identical to
  their source bricks.
- **Lazy allocation.** A scene without explicit materials binds 1³ placeholder
  textures and pays no material-atlas memory. The first materialized revision
  allocates the real atlas, rebuilds the trace and initial bake bindings, and
  uses zero-initialized existing material texels (coverage 0) for bricks baked
  before the material arrived. New and rebaked bricks fill their samples.
- **Trace and lighting.** Material coverage is sampled at the hit and blended
  with the painted/clay base: `albedo = mix(base, explicit, coverage)`,
  metalness and roughness follow the same coverage sums. Metalness/roughness use
  a metallic-roughness GGX sun term with shadow visibility plus a procedural
  daylight/studio environment reflection. There are no screen-space
  reflections or GI. Materialized scenes use PBR for the base as well; scenes
  with no explicit materials keep the legacy shading path.
- **Authoring and invalidation.** The browser panel has a Material select for
  new additive edits (Inherit plus four presets); subtract edits ignore it.
  The sculpt workspace has the same presets and an editable **Custom** entry in
  its own shelf, with Color / Metal / Rough controls shared with the viewer
  panel. Editing any material value while a preset or Inherit is selected forks
  it into Custom; the header swatch and subtitle preview the chosen material
  for additive dabs.
  `?material=0..4` selects the initial preset. The picker value rides through
  the brush stamp, session palette, freezing, and undo/redo. `EditSpec` and
  animation state preserve materials. `EditChange::material_changed` makes a
  material-only `replace_material` change use the conservative revision path:
  every resident brick is re-verified through the geometry proof, then the
  bricks the edit can influence are rebaked. That is not a dedicated
  material-only dirty proof, but it keeps the work bounded by the edit's
  influence instead of the whole stack. Material palette entries are immutable
  per revision (no palette-entry editing UI). The browser edit-planner workers stay
  geometry-only: their wire request encodes sphere operators and geometry for
  cell/active-list planning, while the main thread's published revision carries
  the materials and palette, so a worker round-trip cannot drop material data.
- **CPU reference.** `render_frame_with_edit_list` in
  [`render.rs`](../crates/sdf-core/src/render.rs) renders a list's material fold
  with an approximate PBR shader. Lists without explicit materials delegate to
  the unchanged legacy renderer.
- **Scenes and docs.** `?scene=materials` / the Materials catalog entry loads
  [`material_showcase`](../crates/sdf-core/src/examples/materials.rs):
  brushed metal and matte plastic smooth-unioned into clay, a hard-union
  polished sphere, and two explicit materials blended together. README and
  browser-viewer docs describe the picker, scene, URL parameter, memory cost,
  and the opacity limitation. A browser capture is committed as
  [`artifacts/web_materials.png`](../artifacts/web_materials.png).

### Validation run

- `cargo test -p sdf-core --test materials`: 7 tests (fold semantics, session
  round-trip, conservative material-only invalidation, CPU render with a
  material and legacy path without one).
- `cargo test -p sdf-gpu --test materials`: 4 tests (materialized render differs
  from the same geometry without material, GPU 4³ material-brick corners match
  the CPU fold through a blend gradient, a streaming revision lazily enables the
  material atlas and a material-only removal rebakes, and alias-copied fixed
  fallback bricks copy their material records byte for byte).
- Existing `sdf-core` and no-material clipmap/brickmap shader suites were also
  used as regression checks.
- Headless Chrome 159 with WebGPU at 720p, materials showcase: 9 levels, 4936
  slots, 33 ms build, 54 MiB material atlas (384³ distance atlas). Headless
  foreground rates varied across runs (33–55 fps for the same materialized
  showcase); a two-run A/B with `?perf_no_materials=1` found no separation
  outside that noise. A Large World run
  with `?material=2&perf=1` and a held smooth-union click submitted five
  materialized revisions, reported `materials 128 MiB` in the HUD, and rendered
  a metal blob blended into the terrain with no stream failures. A sculpt
  workspace smoke run selected Polished metal in the shelf, updated the header
  swatch/subtitle, and sculpted a polished-metal dab into the clay (captured as
  [`artifacts/sculpt_materials.png`](../artifacts/sculpt_materials.png)). A
  second smoke run edited Color, Metal, and Rough in the sculpt shelf; the
  picker switched to Custom, the viewer panel mirrored the values, and the
  sculpted dab used the custom material (captured as
  [`artifacts/sculpt_material_editor.png`](../artifacts/sculpt_material_editor.png)).
  These are smoke measurements, not isolated GPU trace timings.

### Remaining work / deliberate limits

- Opacity and all transparency work in §8. The material atlas already reserves
  an opacity byte, but no traversal or compositing exists.
- Per-primitive materials inside non-flattenable CSG subtrees.
- Material palette-entry edits and a dedicated material-only dirty proof (the
  conservative geometry proof currently re-verifies resident bricks).
- PBR in the pruned-tape/global-tape debug backends (`brickmap`, `dense`,
  `teacher` keep legacy shading and do not bake materials).
- A sparse mixed-brick material record and a sparse uniform-brick id
  representation, if browser memory measurements justify them.
- An optional reflection ray or screen-space reflection for metals.
