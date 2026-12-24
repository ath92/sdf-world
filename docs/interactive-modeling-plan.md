# Interactive SDF modeling roadmap

**Ready to test — 3D, live Add and Subtract.** Brush responsiveness comes before part-local sculpting (3C). Work through the steps below, report when each is ready to test and continue without waiting for user validation. Keep earlier feedback and automated evidence separate.

The goal is to move, reshape and sculpt named parts without losing fine detail or the ability to edit their parameters. The browser editor is the reference experience. A hand drag, a reviewed agent proposal and a future image-fitting tool should all target the same model and edit history.

## How to resume

Start here when returning to this work. Keep one current checkpoint, record evidence below, and suggest a specific interaction at each checkpoint without pausing work. Record feedback separately from automated test results. Resolve visible defects before moving on. If an experiment changes the sequence, record why and the next validation task. Keep the [editor guide](model-editor.md) accurate for the shipped behavior.

| Step | Deliverable | User validation | Status |
| --- | --- | --- | --- |
| 0 | Signed, packed selection fields and hard Booleans | Move the dial, dish and grille trim | Baseline at `62dfe9a` |
| 1 | Shared geometry for mirrored transforms | Pick either side of the rover and move the microphone’s paired cutters | Validated |
| 2 | Accurate distance bands for a single smooth operation | Slide two solids together and drag a rounded cutter through one | Validated |
| 3 | Ordered evaluation of nested blends and reflected groups | Move an elephant leg, toe and head independently, then orbit during refill | Previews liked, camera retest carried into 3A |
| 3A | Include world-space brush dabs in selection previews | Add, cut, then move a leg and the head | Validated |
| 3B | Preserve world Grab deformations in previews | Grab a cheek, then move the head and a distant leg | Spatial evaluation implemented |
| 3B, publication | Keep the released pose visible while the world refills | Move Head twice after Grab, switch to Foreleg and orbit | Validated |
| 3B, long histories | Replace the fixed dab cutoff with bounded compilation and spatial work limits | Move Head after more than 128 Add/Subtract dabs, with and without Grab | Implemented, feedback welcome |
| 3D | Live Add and Subtract previews | Draw long strokes, release, immediately continue and undo | Implemented, ready to test |
| 3C | Part-local sculpt layers and an explicit World target | Sculpt the trunk and move, mirror and scale it | Next |
| 4 | Spatial pruning and bounded resolution | Repeat those drags on a dense model and inspect contact seams | Planned |
| 5 | Persistent selection cache | Alternate between grille and knob, undo, then reselect | Planned |
| 6 | Live parameter edits with analytic and cached operands | Change hole diameter, pitch and bevel while inspecting the grille | Planned |
| 7 | Reproject detail after structural changes | Change trunk proportions and review any displaced detail | Planned |
| 8 | Shared manual, agent and fitting edits | Compare the same change made by hand and by proposal | Planned |

## Baseline and acceptance criteria

The authored model, ordered operations and accepted history are authoritative. Cached fields and preview programs are disposable. A drag updates a transient pose, Escape restores the previous state and release records one undo step. Keep the last valid preview paired with its world revision until its replacement is ready. Never silently omit a cutter or change operation order in a high-detail preview.

At baseline, hard selections use a local field, an old-footprint restoration patch and an optional stationary mask. Four scalar bricks share a filtered RGBA16Float slot. Each atlas fits 65,536 sampled bricks and up to 70 MiB including page tables. The current adaptive preview handles cold or unsupported selections. Retain the inexpensive single-object path and disclose cases that need coarser spacing or fallback.

For each step:

- Compare field values against a fresh ordered CPU evaluation at the edited pose. Include overlaps, thin walls, grazing angles, sign changes and the old footprint. Compare held and settled browser views from the same camera. Check normals as well as silhouette.
- Measure in WebGPU with `?perf=1`. Record viewport, preparation time, spacing, bytes, cached samples, new bakes, preview rate and p95 input-to-submit time separately from release and publication. Use the same camera and device for before/after runs. A prepared rigid drag should require no rebaking of moving geometry.
- Exercise rapid Move, Rotate, Scale, cancel, undo/redo, switch selection during preparation and switch back to Sculpt. Keep the desktop and touch [smoke checks](model-editor.md#regression-check). Recheck repeated Add/Subtract, mirrored Grab and orbit when changing shared renderer or sculpt code.
- At baseline, prepared microphone drags at 1280 × 720 reached 57–60 updates/s. Preparation ranged from 44 ms for the dish to 1.39 s for a cutter array. Use this as a comparison on the same machine, not a guarantee on other devices.

## Transform editing

### 1. Mirrored transforms

Bake the selected subtree once in its own space. Compose parent pose, reflection in parent coordinates and editable pose for each instance. Cull missed instances, transform gradients back to world coordinates, and union copies before applying the parent operation. For a cutter, subtracting the union matters when copies overlap. Restore every previous footprint and preserve the cache across successive gestures. Support one to three axes, rotated parents, mirrored groups and additive descendants. A child constrained separately inside each reflected group needs per-branch evaluation in step 3 if it cannot be factored exactly.

Expose one editable ID. Anchor the primary control on the clicked copy, reflect its drag axes and show linked copies without adding competing hit targets. Test selecting from the tree as well as the viewport. Check overlap at the mirror plane, asymmetric geometry and a cutter passing through the plane.

### 2. Single smooth union, difference and intersection

Keep actual signed values in a band around each participating surface. Derive a conservative interval of required input distances from the polynomial smooth operator, blend radius, scale and interpolation margin. Expand planning bounds, restoration coverage and pruning accordingly. A sign-only page is safe only when its value cannot influence the result. Handle scaling down, which can require a wider local band, by preparing more coverage or falling back.

Evaluate the two distances in common world units, reuse the model’s smooth functions, blend gradients and use conservative ray steps. Test a new surface forming in previously empty space, an inside fillet, smooth subtraction, zero radius, broad radii and a scale change. Track extra bricks against the hard operation. Start with one dynamic blend, including a mirrored operand, before generalizing.

### 3. Ordered evaluation

Compile the selection path to a small program with cached operands, transforms, hard and smooth operators, and explicit reflection scope. Precompose static prefixes and independent subtrees. Replay subsequent operations in authored order. A selected cutter inside a mirrored group must cut its own target before the group copies are unioned. Never distribute smooth operations across siblings. Propagate required distance intervals backwards through the program and bound program size, operand count and memory. Compare every elephant selection against the reference evaluator, including smooth cuts and mirrored descendants.

### 3A–3D. Shared sculpting and modeling

Moved forward from step 7 after the user reported sluggish brushes and a scene-wide drop in transform detail after sculpting. In Chrome, one Add dab changed the elephant Foreleg from 22/22 cached samples to 0/22 with a 40–48³ fallback grid. A sustained Add stroke submitted 16,484 brick bakes. Treat preview correctness and brush latency as separate tests. Announce testable milestones as work continues.

- **3A · World dabs.** Send the selection worker the exact model and stroke history for the published or replacement revision. Compose the moving model first, then replay hard, smooth and mirrored dabs in their authored order. Keep the existing document and model tree intact. Check touching and distant strokes, repeated releases, undo, redo, save and reload. Keep a complete fallback for unsupported histories.
- **3B · World deformations.** Evaluate each deformation at its original place in history, including dabs before and after a Grab. Bound the affected footprint and ray step conservatively. Test shifted symmetry planes, accumulated fields and moving a part out of a warped region. Keep old projects world-anchored.
- **3D · Brush feedback.** Preview the latest stroke against its press snapshot, accumulate ordered dabs locally, and coalesce redundant brick bakes without losing undo steps. Hold the image through publication. Compare sustained Add/Subtract, mirrored Grab and immediate repeat gestures with the same radius and camera on the elephant and Clay Sphere. Record input-to-submit, missed frames, brick counts and time until fine refill.

  1. Capture the surface at press and evaluate Add and Subtract locally in the renderer. Preserve strength, smoothing, symmetry and the existing press surface for picks. Keep a direct path for unsupported cases.
  2. Interpolate the pointer path at brush spacing. Publish overlapping edits together, retain every authored dab and undo handle, and keep the preview until replacement coverage arrives.
  3. Compare the same desktop WebGPU strokes on the elephant and Clay Sphere. Check fast repeats, history, Grab, touch input and visual continuity. Measure input to visible submission separately from publication and refill. Aim for 60 Hz feedback and under 25 ms to submission. Report misses explicitly.

- **3C · Part layers.** Offer a visible World or selected-part target. Store local operations with stable part IDs. Transform brush positions, radii, normals and Grab vectors into part space before the parent mirror and Boolean operations. Preserve local and world edits through undo, redo, save and import. Report when mirrored geometry is ready to test and specify which copy receives a stroke.

### 4. Local cost and fidelity

Use interval bounds to discard operations that provably cannot affect a region during the drag. Invalidate those proofs when a pose leaves their validity region. Reuse pruned tapes, keep high resolution near potential zero crossings and test coarser outer bands against an error tolerance. Benchmark edits early and late in a long blend chain. Track skipped instructions, preparation latency and peak memory. Retain the simple hard paths when they suffice.

## Beyond transforms

### 5. Persistent caches

Separate immutable local geometry from revision-specific masks and restoration patches. Key entries by geometry, sampling policy, required band and dependencies. Share identical instances, keep recently selected parts, prewarm likely selections when idle and evict under a measured byte budget. Pin live and replacement data until handoff. Test edits, undo, cancellation, project changes and forced memory pressure for stale geometry.

### 6. Parameters and mixed representations

Represent an operand with bounds, distance evaluation, gradient, error and parameter dependencies. Choose analytic primitives, finite repetition, cached subtrees or incremental rebakes based on measurement. Keep shape-specific behavior in the general evaluator. Start with radius and array pitch, then bevels and structural changes. Use fixed controls first. Revisit agent-generated declarative controls only after edits are validated, reversible and performant.

### 7. Structural edits after sculpting

Build on 3C. For topology changes, prototype reprojection with a visible review step and a reversible fallback before promising detail preservation.

### 8. Shared edit and optimization interface

Use stable parameter IDs, units, bounds and transactional patches across manual editing, agent proposals and fitting. Preserve analytic operations and transform dependencies so a future differentiable evaluator can consume the same graph. Test forward parity and gradients against finite differences before image fitting. Validate the first shape-only fit using diagnostic depth, normal and silhouette views and a held-out camera. Keep evaluation and proposal acceptance separate.

## Checkpoint log

- **0 — baseline.** The microphone and rover contain 28 and 9 directly mirrored parts respectively. All 39 elephant selections cross a smooth dependency. These are structural counts, not measured cache coverage.

- **1 — user validated, 2026-12-24.** In isolated Chrome WebGPU at 1280 × 720, the microphone’s mirrored wrap cutter prepared at 17.86 mm in 1.26 s (43 MiB). Move and Rotate each delivered 59 updates/s with zero new bakes during the measured drags and 19.1/20.3 ms p95 input-to-submit. One cold start took 5.03 s and the edit worker timed out into serial planning. The rover’s reflected eyes and boots took 31/58 ms to prepare with 5/7 MiB atlases. Their Move tests ran at 59/60 updates/s. Rapid mirrored cutter edits, five undos, linked picking, desktop and touch-layout smoke tests passed. Up to eight poses share one local field. Separately masked branches within a reflected ancestor remain on the adaptive path until step 3.
- **2 — user validated, 2026-12-24.** [Open the three operations](http://127.0.0.1:8120/?model=blends&mode=model). Move **Join** along Y, move the paired **Scoop** along X and move **Trim**. Each belongs to a separate group in Parts. Compare the transition during dragging and on release. The engine retains asymmetric distance bands, scales a selected part’s own blend radius and preserves stationary radii. Multi-operation dependencies still need step 3.

  At 1280 × 720 in Chrome WebGPU, eight Move and Scale runs covering both operands of all three operations stayed at 17.86 mm spacing with 59–60 updates/s, zero extra bakes, 10.4–25.7 ms p95 input-to-submit across the measured cases (see below for individual results), and 106–547 ms preparation. The first cold frame took 5.49 s. With controls hidden, live and settled silhouette masks differed by 1–12 pixels in the central 880 × 430 crop. This tests one camera, not an all-angle error bound.

  | Moving part | Transform | Atlas | Preparation | p95 input to submit |
  | --- | --- | ---: | ---: | ---: |
  | Join | Move | 34 MiB | 547 ms | 10.4 ms |
  | Scoop | Move | 12 MiB | 121 ms | 21.0 ms |
  | Trim | Move | 17 MiB | 204 ms | 23.6 ms |
  | Block | Move | 13 MiB | 140 ms | 14.5 ms |
  | Join | Scale | 34 MiB | 546 ms | 18.3 ms |
  | Scoop | Scale | 12 MiB | 106 ms | 12.8 ms |
  | Column | Move | 17 MiB | 204 ms | 12.4 ms |
  | Base | Scale | 34 MiB | 517 ms | 25.7 ms |

  Additional checks passed for rapid Move, Scale, Rotate and Escape on Join, Scoop and Trim. All five committed changes on each were individually undone and compared to the saved models. Growing Join beyond 2× and shrinking Base below 0.5× switched to adaptive sampling, and cancel restored the original source. Those two mixed-resolution runs reached 59 and 51 updates/s. The desktop blends and microphone smoke tests passed, including sculpting, save, import and reload.

- **3 — ready for user validation, 2026-12-24.** The worker compiles the ordered expression with a separate call to the shared local shape for each occurrence of the selected ID. Each reflected branch retains its own cutters. The GPU evaluates inside the union of the previous and current footprints. Rigid releases retain the program, snapshotting the exact footprint at release so a newer drag cannot change the pending revision.

  We brought some spatial pruning from step 4 and analytic operands from step 6 forward. A separate wide-band atlas for each sibling would make memory grow with the number of blends. Instead two 24³ tables select pruned analytic programs in world and local space. Forward intervals account for arbitrary moving poses and scale from 0.5× to 2×. Backward propagation retains both signs for evaluation and only the positive reach for footprint bounds. The shader clamps the final distance to ±0.25 m, the proven interval. Boundary cells extend to infinity, so a ray outside either table never falls back to evaluating the entire original list. The simpler brickmaps still handle independent branches and arrays. See [limits and examples](model-editor.md#nested-blends-and-mirrored-groups).

  The Rust test decodes the transferred programs for all 39 selections at 320 points each after translation, rotation and uniform scaling. All 12,480 comparisons to freshly compiled geometry passed within 0.00002 m in the clamped interval. A separate overlapping mirrored cut followed by smooth intersection checks that a cutter cannot remove material from the opposite branch. Invalid offsets and recursive local calls are rejected.

  Chrome WebGPU at 1280 × 720, 75 pointer moves per drag, default view. Preparation runs from opening the part picker to readiness. The byte counts cover the GPU program alone. All submitted samples used the cache with zero additional bakes during motion. The 17.86 mm reference voxel sets tracing tolerances. It does not sample the geometry.

  | Part | Tool | KiB | Ready | Cached updates | Updates/s | p95 input to submit |
  | --- | --- | ---: | ---: | ---: | ---: | ---: |
  | Foreleg | Move | 573 | 141 ms | 73 | 58 | 28.2 ms |
  | Hind toe middle | Move | 652 | 191 ms | 71 | 56 | 22.0 ms |
  | Ear cup | Move | 536 | 117 ms | 71 | 57 | 29.7 ms |
  | Head | Move | 855 | 86 ms | 45 | 36 | 26.7 ms |
  | Trunk | Move | 928 | 59 ms | 53 | 41 | 24.4 ms |
  | Ear cup | Scale | 536 | 77 ms | 75 | 60 | 10.8 ms |
  | Head | Rotate | 855 | 58 ms | 44 | 35 | 22.7 ms |

  In separate Move runs, hidden-control screenshots compared with the settled view differed by 27 silhouette pixels for Foreleg, 20 for Hind toe middle, 36 for Ear cup, 41 for Head and 33 for Trunk, out of roughly 87,000 foreground pixels each. The largest per-view mean RGB difference, measured as the sum of maximum channel errors divided by foreground area, was under 0.39 on a 0–255 scale. Rapid foreleg Move, Scale, Rotate and Escape stayed cached. Five undos restored the five saved sources in order. Desktop and touch-layout elephant smoke checks and the desktop microphone regression passed, including Add, Subtract, Grab, save, import and reload.

  Before the camera follow-up, two isolated Head Move runs reached 33–34 updates/s. The first release handler returned in 4 ms. Publishing the replacement world took 17.07 s and 12.06 s respectively, with fine refinement continuing afterward. The second run logged 529 frame-backpressure events and no edit-worker plan completions in the retained publication window.

  **Camera follow-up.** The user reported fast previews but stutter when orbiting during refinement. A separate build of `62dfe9a` reproduced the issue. GPU timestamps in the checkpoint 3 build showed median bake times of 22–25 ms per dispatch. Tracing the released Head alone took about 20 ms while turning. The editor kept submitting bakes despite a full presentation queue.

  Authored models now defer new bake batches during navigation and for 120 ms after the last movement. The main frame, scheduled background tasks and edit-worker replies obey this pause. A pending edit reuses the stationary preview image while staging new bricks and uses one larger planning slice per idle frame. Motion, a new preview sample and publication invalidate the image. Active brush transactions and large-world streaming keep their existing schedules.

  A 1280 × 720 Chrome WebGPU test used a 2.08 s two-axis orbit (±90 px horizontally and ±24 px vertically) at startup, at rest and 120 ms after a 24 px Head move on X. Repeat the orbit after publication while fine bricks refill. Compare `present-submit` rates and p95 gaps. These measure submissions, not physical display refresh. The desktop elephant smoke test checks that no bricks bake between moving frames and that streaming resumes.

  | Orbit phase | `62dfe9a` submissions/s · p95 gap | Step 3 before fix | Step 3 after fix |
  | --- | ---: | ---: | ---: |
  | Startup refinement | 25 · 74 ms | 24 · 70 ms | 50 · 32 ms |
  | Settled before edit | 57 · 19 ms | 58 · 18 ms | 48 · 19 ms |
  | Immediately after Head move | 28 · 135 ms | 26 · 133 ms | 59 · 17 ms |
  | Next orbit during the same edit | 16 · 183 ms | 21 · 142 ms | 58 · 18 ms |
  | Fine refill after publication | 23 · 103 ms | Unmeasured | 45 · 25 ms |

  These are individual runs. The final run still had isolated 185 ms and 236 ms gaps during startup and settled navigation respectively, even without any new bakes. After the final post-edit orbit the replacement published in about 3.5 s, followed by fine refill. Continuous navigation delays both. A separate GPU-timed pan test starting 1.3 s into the edit reached 46–47 submissions/s while previewing Head and 57 during the subsequent fine refill.

  Some slow frames blocked inside presentation without filling the queue. The editor now reacts to repeated intervals above 25 ms as well as a full queue. The moving image stepped down to 432 px high during the Head orbit and as low as 360 px during the pan. Stationary resolution and geometry are unchanged.

  **Remaining work for step 4.** Prioritize whole-head and trunk cost, occasional long frames, publication and fine refill latency. Early boundary handling left the ear cup at 1 update/s and the toe at 6. The current profiles above show why conservative edge-cell pruning matters. Compare sustained rates during close-ups, measure skipped instructions and peak memory, and test changes against the same held and settled images. A cold pipeline compile took 5.86 s and triggered serial edit planning. Startup now gives queued worker messages another 250 ms before terminating the pool. Recheck cold starts independently of warm drag timings.


- **3A — mixed world dabs, user validated, 2026-12-24.** The worker reads a project snapshot of the published revision or its pending replacement. It can fold dabs into static masks or append them to the ordered program. The selection ID and model edit counter guard worker responses through brush undo/redo. Existing world strokes stay in place. The authored tree, agent input and save format are unchanged.

  The first implementation handled hard cuts on the microphone but still fell back with the default smooth brush. The ordered evaluator now folds finite arrays of centered spheres, boxes, cylinders and tori in primitive space. CPU tests compared the packed programs with recompiled geometry at 8,840 points near a shifted mirror plane and 3,686 points across the microphone grille, including moving the cutter array itself.

  Chrome WebGPU, 1280 × 720, default camera. The Foreleg drag after one Add stroke went from 0/22 to 22/22 cached samples. After Grab, 0/22 used the selection cache, as expected until 3B. Separate Move runs after Add, Subtract and Add used the 17.86 mm reference spacing and issued zero new bakes during the measured drags.

  | Selection | Program bytes | Preparation | Cached samples | Updates/s | p95 input to submit | Publication |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Elephant Head | 1,232,808 | 138 ms | 24/24 | 18 | 53.1 ms | 3,616 ms |
  | Microphone Gain control | 323,440 | 121 ms | 54/54 | 58 | 16.2 ms | 121 ms |

  With gizmos hidden the held and settled images differed by 41 silhouette pixels out of 86,727 on Head and zero out of 113,033 on Gain control. The mean maximum-channel errors per foreground pixel were 0.37 and 0.12 on a 0–255 scale. These are single runs. Whole-head timing still needs attention.

  The user validated Add and Subtract and requested Grab next. Brush throughput and long histories remain open for 3D.

- **3B — world-space Grab, see the repeated-dab follow-up below.** Each group of operands shares the inverse map for the Grabs that followed it. The ordered program switches maps only when the surviving operands require it, always starting from the original world coordinate. It reuses the bake shader for both analytic gestures and sampled displacement bricks. Each cell prunes against the corresponding mapped bounds. The old and new footprints expand by the model’s maximum displacement within the affected region. Ray steps account for the field’s Lipschitz bound there.

  The packed evaluator matched a freshly rebased model within 0.00002 at 13,140 sample points. This test round-trips the project, uses a shifted symmetry plane, two Grabs and dabs before, between and after them, then moves a mirrored part through and out of the affected region. It checks both recent and consolidated maps.

  In Chrome WebGPU at 1280 × 720, Foreleg after Add, Subtract and Grab went from 0/22 cached samples in 3A to 18/18. A separate Head test interleaved two overlapping Grabs with Add, Subtract and Add. The worker prepared an 8,627,468-byte program in 156 ms. The reference spacing remained 17.86 mm. Neither measured Head drag triggered additional selection bakes.

  | Head drag | Cached samples | Updates/s | p95 input to submit | Trace height while moving |
  | --- | ---: | ---: | ---: | --- |
  | Fixed resolution | 21/21 | 15 | 57.4 ms | 720 |
  | Adaptive screen resolution | 27/27 | 25 | 31.7 ms | 720 → 540 → 432 → 360 |

  These are single runs. The held image returned to 720p. With controls hidden, the held and settled silhouettes differed at 41 of 86,727 foreground pixels in the comparison crop. Mean maximum-channel error was 0.38 on a 0–255 scale. The release handler took 8 ms. Publication still took 4.84 s and fine refill continued afterward. Undo caused a 1.28 s slow frame on this workload. Whole-head timing remains an issue.

  The desktop elephant smoke test now switches from Grab directly to Model and checks cached Head and Foreleg drags, including Escape. Desktop and touch-layout elephant tests and the desktop microphone test passed save, import and reload. The microphone reference test also checks Grab as the only stroke, with both a moving control and a moving array of cutters. The core and GPU library suites and web tests passed (202 tests, one optional GPU timing test skipped).

  **Limits and next validation.** The 16 MiB program cap includes shared displacement fields. Histories over 128 dabs, explicit materials and unsupported programs still use the adaptive geometry preview. Validate the cheek and distant leg as described above, paying attention to softness during motion and any jump on release. Once validated, move on to 3C. This checkpoint does not change the live Grab brush.

- **3B follow-up — repeated smooth dabs, 2026-12-24.** The user reported extreme lag while moving Head. Reproduced without Grab on a fresh elephant in Chrome WebGPU at 1280 × 720, default camera. Each stroke went 120 CSS pixels across the face with the default brush, alternating Add and Subtract. After selecting Head and waiting for preparation, drag X back and forth, then cancel. Measure submitted pose updates rather than the general frame counter. Short runs with only three or four slow frames give approximate rates.

  | Dabs | Preview | Head updates/s |
  | ---: | --- | ---: |
  | 0 | High detail | 29.4 |
  | 20 | High detail | 0.7 |
  | 62 | High detail | 0.8 |
  | 102 | High detail | 0.5 |
  | 123 | High detail | 0.9 |
  | 144 | Adaptive 44³ grid | 29.6 |

  The first 20 dabs took 83 ms to prepare. Every pose used the cache and CPU pose submission took less than 1 ms. The GPU stalled subsequent frames. In the ordered compiler, `moving_range` accumulates a blend radius for each smooth operation in the relevant direction. This widens both the traced region and the distance range the local program must evaluate. A repeat with 21 dabs expanded the Head box from 17 × 13 × 9 to 59 × 53 × 32 scene units. At 63 dabs it reached 100 × 93 × 56.

  A separate control run on fresh geometry with Smooth at 0% kept the original Head bounds and high-detail cache, with 29.2 and 29.9 updates/s at 20 and 62 dabs. The setting affects future strokes only.

  Diagnostic overrides confined to a temporary browser context kept the edited world program. Restoring only the original footprint yielded 5.2 and 5.3 updates/s at 21 and 63 dabs. Also restoring the original local program yielded 29.6 and 30.2. These overrides can clip real changes and are unsuitable for production.

- **3B fix — spatially bounded brush evaluation, awaiting user validation.** The worker computes the ordinary selection footprint from the authored model. For smooth dabs it also computes the widest possible reach of the selected part. Only the intersection of that reach with the brush bounds can extend the ordinary footprint. The previous and live poses use the same calculation, including deformation and mirrored copies. In each world cell the compiler propagates the required distance interval through surviving dabs. The GPU uses a second local table only when that interval exceeds ±0.25 m at the model input. Both tables share identical blocks. No brush operation is reordered or approximated.

  Matched Chrome WebGPU runs at 1280 × 720, with the original camera, default smooth brush and identical pointer paths. Dab counts vary slightly with event timing. All entries through 122 dabs used cached poses at 720p. The Head footprint stayed at 16.98 × 12.54 × 9.08 scene units. Preparation for the brushed examples took 87–103 ms. The 122-dab program used 2,092,632 bytes.

  | Dabs before / after | Previous updates/s | New updates/s | New cached poses |
  | --- | ---: | ---: | ---: |
  | 0 / 0 | 29.4 | 29.2 | 74/74 |
  | 20 / 21 | 0.7 | 29.0 | 74/74 |
  | 62 / 62 | 0.8 | 28.4 | 72/72 |
  | 102 / 103 | 0.5 | 25.2 | 65/65 |
  | 123 / 122 | 0.9 | 24.9 | 63/63 |

  The existing 128-dab and 16 MiB limits still apply. At 143 dabs the preview used the adaptive 44³ grid. The [editor guide](model-editor.md#regression-check) includes a repeatable browser benchmark. The table reports single runs and the original sub-1 Hz rates are approximate. A repeat with the repository benchmark measured 29.0, 28.8, 26.2 and 25.0 updates/s at 20, 61, 101 and 121 dabs. The first cold browser run had a 6.07 s startup frame.

  A separate test interleaved Grab with three smooth strokes (62 dabs). All 63 submitted poses stayed cached. The trace height adapted down to 360 during movement and recovered to 720 when held. The held and settled images differed at 41 silhouette pixels out of 86,727 foreground pixels in the comparison crop. Mean maximum-channel error was 0.35 on a 0–255 scale. Undo restored the model. Publication still took 4.81 s after an 8 ms release handler, and undo produced a 1.28 s slow frame.

  Reference tests cover 63 mirrored dabs on the elephant with and without Grab at three scales, including translation and rotation. A separate bridge test checks that blending can create a surface outside the initial selection footprint and that moving away restores the gap. The core, GPU and web suites passed 204 tests with the optional GPU timing gate skipped. Desktop and touch-layout elephant checks and desktop microphone checks passed, including save, import and reload. Validate the repeated strokes and Grab before continuing to 3C.

- **3B investigation — longer histories and coarse frames after release, 2026-12-24.** The user reported occasional seconds of coarse detail after a move and questioned the 128-dab cutoff. An isolated build routed longer histories to the ordered compiler with a temporary guard at 448. At this point the shipped guard was still 128. On the same Chrome WebGPU elephant test at 1280 × 720, all measured poses stayed cached. These are single runs with overlapping Add/Subtract strokes and no Grab.

  | Dabs | 123 | 144 | 207 | 268 | 330 | 392 | 433 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Head updates/s | 24.9 | 24.5 | 19.3 | 16.6 | 15.1 | 13.6 | 13.6 |
  | Preparation (ms) | 102 | 113 | 130 | 142 | 157 | 159 | 177 |

  In a separate instrumented run, the default elephant Head move deferred 194,747 fine cells. The released preview stayed pixel-identical in the comparison crop at publication while resident L0 bricks fell from 15,795 to 896. Selecting Foreleg during the next refill cleared that coverage. After a cheek Grab and a Head move, waiting for full detail filled 53,863 of 64,000 atlas slots. A second Head move with Head still selected estimated 53,659 replacement bricks against 10,137 free slots. The rejection forced a renderer rebuild, dropped the preview and restarted with 0 L0 and 8,866 L1 bricks. This failure occurred with a single Grab and no sphere dabs.

  **Proposed follow-up before 3C.** Separate the committed display from selection lifetime. Keep the final pose and evaluation program through incremental publication, selection changes and renderer rebuilds until its replacement has enough coverage. Account for deferred L0 work separately from immediately needed slots and retain unchanged bricks. For longer histories, bound recursion or remove it from the brush suffix, then budget compilation and GPU work by the operations that survive spatial pruning, encoded bytes and actual frame cost. Retest both sequences, including a change of selection during refill.

- **3B publication continuity, 2026-12-24.** A cached release now snapshots its pose and shares its existing GPU storage with the editor. The display is tied to the accepted revision. Changing selection or cancelling a later drag leaves that display available. A live drag or brush capture takes precedence. Ordered programs can also cover the previous patch during the next move. Publication checks both the vacated and destination footprints, and a forced same-device rebuild can rebind the accepted cache. The renderer drops the display when replacement coverage is ready or when another revision supersedes it.

  The atlas admission estimate now excludes L0 residents deferred to regional refill. Those retiring slots can replenish the edit reserve after the normal fence. Only currently free slots can back allocations. A stream regression test repeats the move with no free slots above the reserve and verifies coarse-only replacement and the published slot map.

  In desktop Chrome WebGPU at 1280 × 720, a cheek Grab and two Head moves (+22 px, −34 px) now both published incrementally. The second started from 53,863 of 64,000 slots. Publication took about 4.8 s from release, and the final refill finished about 32.9 s from release. The released preview stayed active as L0 dropped from 44,992 bricks to 197, then retired with 45,354 L0 bricks. The comparison crop (860 × 500, controls hidden) was identical to the held image at both swaps and after selecting Foreleg during the second refill. The same check passed without Grab. In the settled second Grab view, 37 silhouette pixels differed across 86,099 foreground pixels. These are single runs.

  Disabling progressive publication for the Head move deliberately exhausted the atlas. The fallback retained the accepted display at zero L0 bricks. The comparison crop had no silhouette changes or channel differences above 25/255 after rebuild or reselection. The rebuild still stalled the browser, including 1.31 s and 2.23 s frames. Reusing the preview preserves visual coverage while the world bakes independently. Reducing the remaining bake time and rebuild stalls is separate work.

  A separate run selected Foreleg 250 ms after release, before publication. All 77 navigation frames during the subsequent orbit reported an active pose. The crop matched exactly at publication and had no silhouette differences on returning to the original view. The browser logged a 109 ms frame. The desktop elephant smoke test now checks the retained pose after the new selection is prepared. Desktop elephant, touch-layout elephant and desktop microphone checks passed, including save, import and reload. The Rust core, stream edit, GPU and web suites passed 227 tests with one optional GPU timing test skipped.

- **3B long brush histories, 2026-12-24.** The user validated publication continuity. The selection compiler now walks long operation chains using heap storage. It bypasses recursive mask construction for deeply nested constraints. The ordered compiler checks groups of 16 consecutive dabs in reverse, widening the required distance interval to account for later blends. It emits surviving operations in authored order. The 1,024-operation limit applies per emitted cell. A plan that exceeds this or the 16 MiB storage budget declines completely. The document limit remains 4,096 dabs.

  Desktop Chrome WebGPU at 1280 × 720, overlapping smooth strokes on the elephant, no Grab. Each row is a single Head drag. Every sampled pose used the prepared program at full trace height.

  | Dabs | 123 | 144 | 206 | 269 | 330 | 391 | 431 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Head updates/s | 25.3 | 24.4 | 19.3 | 16.8 | 14.6 | 13.7 | 13.7 |
  | Cached poses | 64 | 62 | 49 | 43 | 38 | 36 | 35 |

  The [repeatable editor benchmark](model-editor.md#regression-check) measured 19.0 updates/s at 206 dabs, then 18.1 updates/s after a cheek Grab with the same dabs. Preparation took 69 ms and 91 ms respectively. All 49 and 46 poses stayed cached. Grab reduced the moving trace height as far as 360 pixels.

  A synthetic Wasm compilation check used the full 4,096-dab document capacity on a sphere. The spread-out hard edits took 77 ms to compile to 3,275,796 bytes, with at most 41 world operations in one cell. A second document with 600 coincident alternating hard dabs correctly declined the high-detail path. These are compiler checks, not interactive rates. Native reference tests compare the encoded fields with rebased geometry, including the last sparse dab and 192 mirrored smooth dabs spanning a Grab. A separate 129-dab microphone test checks local atlas reuse.

  A separate release test interleaved Grab with eight strokes (167 sphere dabs). All 52 Head samples stayed cached. The held image returned to 720p and the comparison crop was identical at publication, 4.77 s after release. After the world finished refining, 41 silhouette pixels differed across 86,727 foreground pixels. Undo restored the model. The core, GPU and web suites passed 207 tests with the optional GPU timing gate skipped. The new tests also cover an early batch that enters the required distance band only through a later smooth blend.

- **3D, live Add and Subtract, 2026-12-24.** Moved ahead of 3C after the elephant exposed slow dab feedback. The browser now schedules a frame on incoming brush input and interpolates the path in screen space, including coalesced points, bends and the final pointer-up segment. Picking and surface normals use the immutable press revision. Holding still adds one dab.

  The renderer uses the Grab volume allocation to cache the local press field. It fills only newly exposed texels until the footprint needs a new origin or spacing. The trace evaluates an ordered list of signed spheres with the authored smoothing. Each symmetry copy gets its own base field, and a reflected sphere blends once. Multiple picks in a frame share a capture. At 256 staged dabs the accumulated operations become the new sampled source, with the original CPU picks and per-dab undo intact.

  Release queues a single revision. Large append batches can publish coarse levels first. The overlay stays visible until fine cells covering that stroke and any overlapping pending gestures have returned. Repeated presses pick from the latest accepted revision and can extend the overlay while a preceding revision is still in flight. Changing symmetry with an incompatible pending revision, explicit materials and unsupported captures use direct baking. A large footprint can soften the sampled base during a long stroke. Continued editing can also increase source capture cost.

  **Browser measurements.** Headless Chrome WebGPU on Apple M4 Pro, 1280 × 720, default camera and brush. The [live brush benchmark](model-editor.md#live-brush-benchmark) sent 60 moves across 120 pixels for each Add, Subtract and repeat Add. Direct mode uses the previous sampling schedule, so it can place fewer dabs along the same path. Times start at the browser event and end at frame submission. They exclude scanout. Submission rates include repeated images between dabs.

  | Scene and path | Dabs | Queued revisions | World brick bakes | Median dab latency (ms) | p95 dab latency (ms) | Submissions/s | Blocked callbacks |
  | --- | ---: | ---: | ---: | --- | --- | --- | --- |
  | Elephant, direct | 61 | 61 | 47,259 | 57.5 / 40.7 / 74.9 | 111.9 / 146.4 / 117.4 | 22 / 33 / 19 | 68 / 46 / 74 |
  | Elephant, live | 68 | 3 | 5,466 | 15.9 / 16.0 / 15.7 | 32.9 / 16.6 / 49.9 | 51 / 56 / 51 | 19 / 9 / 20 |
  | Clay Sphere, direct | 48 | 48 | 18,857 | 18.3 / 18.5 / 18.5 | 43.4 / 27.3 / 28.2 | 56 / 56 / 56 | 0 / 0 / 0 |
  | Clay Sphere, live | 50 | 3 | 2,120 | 14.7 / 16.1 / 14.5 | 16.1 / 17.0 / 17.7 | 61 / 60 / 61 | 0 / 1 / 0 |

  **Latency and load.** The elephant used 88% fewer world brick bakes. In a first run at fixed image resolution, p95 was 16.2–17.7 ms on the elephant. In a repeat with frequent GPU queue stalls, p95 reached 68 ms. The editor now also applies the existing adaptive ray count during brush motion, returning to full resolution after 120 ms of rest or on release. The table shows the final run. Two strokes fell to 432 pixels high during motion. The elephant missed 60 submissions/s, and two strokes exceeded 25 ms at p95. The slowest dab took 83.2 ms. Clay Sphere kept the full 720-pixel image. These runs show variability under load. They do not isolate the effect of image scaling.

  **Publication.** World publication took 162 / 117 / 81 ms after release on the elephant and 87 / 47 / 45 ms on Clay Sphere. The repeat Add overlay remained for 1,437 ms while 4,491 deferred fine cells returned. Forcing coarse-first publication on all three elephant strokes retained the overlays for 1,480 / 833 / 1,070 ms in a separate run.

  **Continuity and history.** With the cursor hidden, the held and settled center crops showed zero silhouette changes across all three elephant strokes. Between 10 and 35 pixels per crop differed by over 25 in at least one 8-bit channel, out of 108,067 foreground pixels. Fast mirrored pairs recorded 20 dabs on the elephant and 14 on Clay Sphere. Undo removed one dab and redo restored it. Single strokes of 441 and 295 dabs crossed the staging threshold, published once each and retained all their edits.

  **Regression checks.** All 42 Head drag samples after 230 dabs stayed cached, as did all 30 after a cheek Grab. Pose updates measured 16.0/s and 11.5/s respectively. These heavy model transforms remain slower than brush input. Desktop and touch-emulation tests exercised XYZ symmetry and Grab on Clay Sphere. A separate 12-Grab run with a copper dab passed undo, redo, cut and input-race checks, with Grab submissions at 13.0–16.9 ms. Elephant and microphone editor smoke tests covered save, import and reload. The selected Rust suites passed 235 tests with one optional GPU test ignored.

  **Ready to try.** In the [elephant editor](http://127.0.0.1:8120/?model=elephant&mode=sculpt), draw across the forehead, cut back through the ridge and draw again immediately. Toggle symmetry and repeat on the cheek, then undo once. Switch to Model and move Head. Brush edits remain in world space. Checkpoint 3C introduces an explicit target for attaching them to a part.
