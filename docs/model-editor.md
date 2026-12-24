# Modeling in the sculpt editor

See the [interactive modeling roadmap](interactive-modeling-plan.md) for the current implementation and user validation checkpoint.

## Try the local build

Run these commands from the repository root with the Codex CLI on PATH.

```sh
./scripts/build_web.sh --locked
codex login status
python3 scripts/agent_editor.py
```

Open the [microphone in Model mode](http://127.0.0.1:8120/?model=microphone&mode=model) in a WebGPU browser. Each example link creates a fresh browser project. Bookmark the resulting project URL to return to your edits. Projects are stored per browser and origin, so a different port has a separate gallery. Export a .sdfworld file to move a project across origins.

The local server uses [Codex CLI sign-in](https://developers.openai.com/codex/auth/). Run `codex login` and choose ChatGPT if needed. Requests use the signed-in account's Codex allowance. The browser never needs a credential. The static site supports manual editing, and chat needs this local server.

## Interaction

- Click a surface to select its contributing root part. Drag the canvas to orbit. Open **Parts** or the breadcrumb to expand groups and select nested parts and cutters. Click empty space to clear selection.
- Try **Gain control → Dial**. Drag a **Move** axis, choose a **Rotate** axis and drag the ring, or drag **Scale** for a uniform change. Geometry follows the pointer. Release to record one change or press **Escape** to cancel. Numeric fields accept exact parent-space coordinates, degrees or a relative scale factor. Scaling a group adjusts child offsets and geometry together.
- Ask “Make this dial 15% wider and keep its thickness.” The chip identifies the part included with your message. The model and selection travel together. Remove the chip to ask about the whole object.
- Inspect the proposed geometry in the viewport. Adjust it manually or ask a follow-up. **Apply** records the combined change as one undo step. **Discard** restores the previous model. Committed changes autosave. Chat and pending proposals last only in the open editor.
- **Sculpt** restores the brush dock and keeps the selected part in chat. **Target · World** opens the sculpt target picker. Choose a part to attach new strokes to it, or use **Sculpt this part** on the selected part in Model. The target stays visible while you sculpt. Undo and redo cover both brush and model edits during the session.
- For clay or baked examples without a parts tree, describe a new object in chat. Review its thumbnail and choose **Create project** to open a separate editable model.

## Where strokes live

Open the [elephant in Sculpt](http://127.0.0.1:8120/?model=elephant&mode=sculpt). Choose **Target · World → Head**, draw on the forehead and use Grab on the cheek. Switch to Model and move or rotate Head. The ridge and pulled cheek follow it. Uniform scale also resizes the brush marks. A count beside a part shows how many local edits it owns. Undo removes one dab or one deformation gesture at a time.

- **World** is the default when opening a project. A stroke stays where it was drawn when parts move. Switching targets affects subsequent gestures only.
- **Part** edits the selected solid before its placement and its combination with siblings. The ring dims over unrelated surfaces. On a cutter, Add grows the cutter and enlarges the hole. On a group, strokes belong to the combined group surface. Moving a child leaves the group's strokes in the group's coordinates.
- **Linked copies** share one layer. Expand **Head** and choose **Ear**. Brush either ear and the other changes in reflection, even with brush symmetry off. For a one-sided mark, use World with brush symmetry off. Brush symmetry on a part reflects around that part's local axes.
- **Persistence** covers both kinds of strokes in autosave and exported projects. Reopening resets the active target to World. Session undo history and the current chat are temporary.

Use **Inherit surface** for part-local Add. Choose World for painted dabs. The live part preview evaluates the edited shape, its linked copies and surrounding Booleans directly inside the affected region. Grab and Pinch travel with the selected part. You can move Head, choose **Sculpt this part** and dab immediately on the moved surface while the previous move is still baking. Heavy deformation histories and painted geometry can still use a softer sampled preview. Changes to a part's shape parameters do not reproject existing marks to the new surface.

After several Grabs or Pinches the editor bakes the deformed area into local bricks in the background. You can keep pulling or switch to Add while it works. New marks stay live over the last completed shape. If the brush gets ahead of the bake, you may see a softer preview that sharpens after release. Saving, undo and the final world bake use the original strokes.

## Live transforms

Select **Gain control** and drag the Y handle up over the microphone grille. The knob and grille should both retain fine detail. Try moving **Perforated grille** itself to see the housing underneath.

Try **Gain control → Thumb dish** to move a cutter. The old depression fills in and the new one follows the handle. Select **Dial** instead and the dish stays in place. Under **Perforated grille**, move **Front and back even** to shift one array of holes or **Metal screen trim** to change the intersection.

The geometry worker follows the selection through its ancestor groups, preserving operation order. Where the operations allow it, the worker splits the result into a stationary remainder and a moving term. Independent unions need two sparse brickmaps. Hard cuts, intersections and single smooth operations can add a third.

- The local map holds the selected part. Move, Rotate and uniform Scale transform the ray into this field. Groups carry their internal cuts, blends and arrays with them.
- The world-space patch restores the stationary remainder where the previous result must be hidden. For a moving cutter this covers the stationary target, so dragging the cutter away restores the original solid. Otherwise the patch covers the selected part’s old footprint. The published world clipmap supplies the rest of the scene.
- The optional mask holds the stationary operand. The renderer evaluates the intersection, the moving part minus the mask, or the mask minus the moving part. It traces both grids together and flips the normal on cut faces. Uniform interior cells use a signed page entry without allocating a sampled brick. This distinguishes solid material from empty space deep inside a part.

The maps target the finest clipmap spacing at selection time. Up to four independent 8³ bricks share one RGBA16Float slot. The atlas holds up to 65,536 sampled bricks and uses at most 68 MiB for two maps or 70 MiB for three, including page tables. The GPU prepares up to 1,024 bricks per batch. Very large or dense selections can use coarser spacing. Scaling up magnifies the cached samples until the scaled part has been resampled.

You can drag the same selection again immediately after release. For a rigid cutter transform the target stays fixed, so the renderer can reuse the entire atlas. Otherwise the current atlas stays paired with its world revision while a second atlas prepares the next footprint. Move and Rotate copy the local bricks and their page table on the GPU. Scale also resamples the part at its new size. Successive gestures use the cumulative scale relative to the live atlas. Escape restores the last accepted pose. The two atlases can temporarily use up to 140 MiB together. If a previous release still needs a distinct display atlas, the three can use up to 210 MiB. Rigid ordered previews share the same program buffer across release.

The renderer switches the world and selection together when both are ready. If the world publishes coarse coverage first, the selected part stays visible from the cache until its fine cells return. Changing the selection or switching to Sculpt stops the wait for a replacement selection cache. The released display stays available through refinement. If preparation fails or takes over three seconds after the world is ready, publication proceeds and the adaptive path remains available.

The adaptive preview handles input immediately while the maps are being built. A held drag switches to the cached pose automatically when ready. It also handles unsupported brush histories, selections with more than eight linked copies and cases that exceed the program limits below.

### Live Add and Subtract in World

Open the [elephant in Sculpt](http://127.0.0.1:8120/?model=elephant&mode=sculpt), draw across the forehead, cut back through the ridge and start a second stroke immediately. Toggle symmetry and repeat on a cheek. Undo removes one dab at a time. Switch to Model and move Head to check where the edits stay.

On unpainted geometry, each drag picks against the surface at press. The renderer samples that surface in a local grid, grows the sampled area as the brush moves and evaluates the new spheres in order. Each reflected patch samples its own underlying surface. The dab is blended once across the symmetry planes. The editor keeps this preview visible while the released stroke publishes and fine cells refill. Nearby consecutive strokes using the same symmetry can share a preview.

When the GPU falls behind, the editor can lower the image resolution during motion. It restores full resolution on release or after 120 ms at rest. The grid has 96 samples per axis per reflected copy, so very long strokes can soften fine features while held. Every 256 preview dabs the renderer folds the accumulated edits into the sampled source and continues the drag. This only changes how the preview is stored. The document still records each sphere separately. Explicit materials, incompatible pending edits and unsupported captures use the direct bake path.

### Modeling after a World stroke

Add and Subtract work in world coordinates, including smooth and symmetric strokes. Move a part through a dent and the dent stays where the brush cut it. Move the part away and the cut no longer touches it. An additive stroke can remain behind as a separate piece.

The selection worker reads the model and brush history together. It folds the dabs into the stationary fields when possible and otherwise replays them after the model in the ordered program. Each symmetric dab combines its reflected copies before applying the brush operation. Undoing or redoing a brush edit refreshes the selection even when the model tree is unchanged. World dabs stay outside the model tree. Part strokes travel with their owning part in the model source.

Grab also stays in world space. If you add a bump, Grab it and then cut a dent, the bump follows the Grab and the dent starts where you placed it. Moving Head through that region evaluates the transformed head under the existing Grab. Moving Head clear of the region reveals its original shape there. You can still undo the move separately from the stroke.

After a Grab, the selection worker groups the model and dabs by the inverse deformation they share. The GPU uses the same recent gestures and sampled fields as the world bake. During a costly drag, the editor can reduce the number of screen rays in response to GPU pressure. It restores the normal image resolution when you pause for 120 ms or release. This leaves geometric detail unchanged.

One continuous stroke can produce many sphere dabs. The selection compiler no longer stops at 128. It checks which groups of dabs can affect each cell, including the extra reach of smooth blends and Grab. The ordered path allows up to 1,024 operations per cell after pruning, with a 16 MiB program budget including Grab fields. Thousands of spread-out dabs can fit, while a dense cluster can exceed the budget sooner. The existing project format still supports up to 4,096 dabs.

If even one cell exceeds the budget, the editor uses the adaptive preview for the whole selection. Explicit materials and unsupported geometry also use that path. The full brush history still applies on release.

### Mirrored selections

In the [rover](http://127.0.0.1:8120/?model=rover&mode=model), click either eye and drag X. The clicked eye carries the controls and a lighter ring follows the other eye. Both share a single model ID, so the numeric fields show the authored coordinates even on a reflected copy. In the microphone, select **Perforated grille → Wrap left 0 even** to move an array of paired cutters. The renderer samples one local map through up to eight transforms and unions the instances before the cut. For moving additions the restoration patch spans all previous copies.

### Smooth combinations

Open the [smooth Boolean test scene](http://127.0.0.1:8120/?model=blends&mode=model) and expand a group in **Parts**. Move **Smooth union → Join** vertically to break and reform the narrow bridge. Move **Smooth cut → Scoop** horizontally to bring the two depressions together. Move **Smooth intersection → Trim** to change the rounded edge. Select the other member of each pair to leave the tool fixed while moving its target.

A single smooth operation can combine a moving part with a stationary subtree. Its brickmaps retain actual distances where the blend can form, including space away from either input surface. The two distances and gradients are combined in world units. Scaling a tool scales its own blend radius. If the blend belongs to a stationary part, its radius stays fixed. The preview reserves room to grow the former by 2× or shrink the latter’s moving operand to 0.5×. Crossing those limits uses the adaptive preview until the new size is baked. Broad bands can use coarser spacing to fit the atlas.

### Nested blends and mirrored groups

In the [elephant editor](http://127.0.0.1:8120/?model=elephant&mode=model), move **Foreleg** along X. The front foot is a separate part and stays put. Expand **Hind foot → Hind toe middle** and try the same drag. Both toes move in their respective foot frames. Move **Head → Ear → Ear cup** to reshape the recess on each side. Compare that with moving **Head** itself, which carries its children, including the trunk and ears.

For dependent operations the worker caches an ordered program. The renderer evaluates each reflected branch separately, including its cutters, before joining the results. It applies later blends in document order. This path also handles large single blends with more than 64 primitive instances across the two operands when supported.

A 24³ world table and a 24³ local table index short lists of instructions for the stationary scene and the selected subtree. For smooth brush history, a second local table covers the wider distance range needed by blends. Each world cell selects the narrowest of these two ranges that covers its surviving operations. When both tables need the same instructions, they share a single copy. The traced area grows only where the brush bounds overlap the additional reach of a moved or previously placed part.

The table resolution decides which instructions to run. The GPU evaluates the original shapes at each ray sample, so a small feature can be much finer than a table cell. The published clipmap still supplies the rest of the view outside the old and new footprints. Moving or rotating reuses the program across releases. Scaling prepares a replacement while the old program continues to display the edit.

The ordered path supports the editor’s primitives and sweeps, up to eight linked poses, a cumulative scale from 0.5× to 2× and a 16 MiB program per selection. Each table allows up to 1,024 operations per cell and 16 stack entries. Both paths support finite arrays. Ordered programs fold coordinates into the nearest cell for centered spheres, boxes, cylinders and tori. Other array shapes in a dependent chain use adaptive sampling.

### Part brushes and local deformations

When you sculpt a part, the renderer must apply the stroke before the parent transforms, cuts and smooth blends. For a live brush or an unprepared transform on a locally sculpted model, the editor builds a temporary table over the changed area. Each of its 7³ cells (4³ for heavier scenes) stores a reference to the operations that can contribute there. The renderer evaluates those operations at each ray sample. A matching local brickmap supplies the unedited part beneath the brush layer. This keeps small features visible even when the bounds span both ears. The worker uses the same inverse maps for prepared transforms, including rotated and reflected part frames.

A new press picks the latest accepted shape. Its display can cover a preceding move or stroke while the next bake covers only the additional changes. With a stationary view, the browser reuses the traced image during background work and redraws when the view changes or the underlying surface takes over.

The temporary table accepts up to 256 top-level edit records and 2,048 compiled tree items. Individual part dabs live within the tree. The program and per-cell limits above still apply. The trace falls back to sampling for unsupported geometry, explicit materials or a combined local deformation stretch bound above 8. Several large pulls can reach this bound. Without a matching part brickmap, a complex model (over 64 tree items) switches to sampling for temporary patches over one scene unit wide with stretch above 2.5. This keeps large repeated pulls from monopolizing the GPU. Smaller patches and prepared transforms retain the larger budget. The fallback can soften fine features until the grid and world bricks refine.

The local brickmap has a 64³ page table with seven cells per brick axis and a signed band of 0.62 scene units. The worker increases spacing to fit the page table and the brick and program budgets. It skips simple parts with fewer than four primitives, bases containing their own nested deformations and bases with an unsupported distance bound. If a blend needs more range than the atlas provides, the renderer retries the direct program. The base atlas always holds the original geometry.

The displacement worker combines consecutive Grabs and Pinches, trying 40 and then 76 cells along the longest support axis. It checks the rounded samples against the original maps away from lattice points. The resulting texture can replace a matching prefix while the newest pull stays analytic. A Boolean between pulls prevents merging those pulls. The planner declines runs over 32 maps, oversized grids, excessive stretch or a failed error test. The complete history remains available to the fallback and final bake.

#### Progressive local surface bake

After three Grabs or Pinches, the GPU samples a rectangular crop around their combined bounds on the base lattice. It walks the original inverse maps backwards and evaluates any intervening Add and Subtract operations in their authored order. Each generation samples the original base atlas to avoid accumulating blur. The unchanged exterior still reads the base. Trailing dabs and newer pulls stay live over the last matching generation. Only those live maps count against the tracing stretch budget.

Each 8³ tile stores half-precision distances and a slope bound computed from neighboring samples, including a halo. The ray marcher limits steps to the region covered by that bound. The renderer submits up to 512 tiles per eligible frame, reducing the batch for longer or mirrored sequences. It can use spare frames while a part brush is held still. A new generation is visible only after its last batch. If a temporary grid is still on screen after release, it can switch to a matching completed surface without another stroke.

A generation uses at most 8,192 tiles (32 MiB), with at most 512 samples per axis. The cache keeps a complete generation while building its replacement. An existing preview can keep an older texture alive until it hands off. A bake covers up to 96 records through the latest deformation, including up to 16 intervening dabs, and reserves at least 0.12 scene units of signed range after blends. These are preview budgets. An oversized crop, a changed child or a layer outside those budgets can still use the original evaluation paths.

### Adaptive preview and publication

The adaptive path consumes the newest sample per available frame. It reuses the Grab volume to sample the candidate SDF over the old and new bounds of the affected root. Its grid targets one sample per 2.5 screen pixels with 36–96 samples along its longest axis. Its work budget drops on GPU backpressure or repeated slow frames and grows after 20 smooth frames. Fine features can soften and repeated cuts too small for the grid are temporarily suppressed. The source retains every cutter.

On release the editor keeps a display copy of the accepted pose, sharing the prepared selection’s GPU storage. It can keep drawing that geometry after you select another part, while the world fills in fine bricks at both the old and new locations. A new drag or brush capture takes priority. Cancelling a drag reveals the committed surface again. If another drag finishes first, the editor keeps each undo step and can skip intermediate bakes.

The first publication reserves space for the bricks being replaced immediately. Deferred fine bricks are allocated later, in batches. Intersections, structural changes, proposal review and insufficient atlas space can still require a full rebuild. When an accepted cached transform runs out of atlas space, the replacement renderer can reuse the released geometry while it refines. A rebuild can still pause the editor. Sampled previews can still lose detail during a rebuild.

With `?perf=1`, pair `model-preview` and `present-submit` by frame number to measure pointer event to frame submission. A stream event with `publishedEdit` marks publication. On `render-submit` and `render-reuse`, `basePending` tracks a waiting model edit, `revision` identifies the displayed world, `activePose` indicates a live or retained selection, `analyticPatch` indicates a directly evaluated part preview and `refining` reports pending regional work. A retained pose can retire before unrelated regions finish.

### Camera movement during refinement

Orbit, pan and zoom use the current brickmaps and any released selection preview. The editor pauses new model bakes until 120 ms after the last camera movement, then refines around the final view. Continuous movement delays publication. A GPU job submitted before the first movement can still delay that first frame.

If frames repeatedly take longer than 25 ms or the GPU queue repeatedly fills during navigation, the editor reduces the number of rays per frame. The image may soften briefly. The source geometry and brick spacing stay unchanged, and the still view returns to its normal resolution. With `?perf=1`, inspect `navigating` and `traceHeight` on `render-submit` and `render-reuse`. Add `&perf_turn_scale=0` to disable fast-turn scaling and adaptive image scaling for both navigation and transforms after Grab.

## Local bridge

Only sending a message contacts Codex. The loopback server checks Host, Origin, content type and size and accepts one proposal at a time. It sends the prompt, selected ID, parametric source and up to six recent exchanges through a temporary, read-only `codex exec` session with shell tools disabled. Brush data, camera frames and the project gallery are excluded. Responses use a fixed schema for set, scale, append and remove. The editor validates geometry through the existing Rust [shape program](shape-studio.md) before previewing it. A response for an older project or changed source cannot replace the current model.

## Regression check

Run the browser checks with a local Chrome debugging endpoint on port 9222. Add `--touch --width 390 --height 844` to check the compact controls.

```sh
for model in microphone rover blends elephant
do
  node scripts/web_smoke.mjs --url "http://127.0.0.1:8120/?studio=$model&perf=1" --shape-studio "$model" --out "/tmp/$model.png"
done
```

- **Microphone.** A fixed proposal exercises the preview flow offline. Desktop checks cover a held drag during preparation, repeated drags before and after the atlas swap, rigid cutter reuse, a grille cutter array, a nested dial, an intersection, a mirrored cutter, cancellation and Undo.
- **Rover.** Pick the reflected eye, check that its linked marker moves in the opposite direction and undo the edit.
- **Blends.** Drag the three smooth tools without extra bakes, including breaking and reforming the bridge.
- **Elephant.** Orbit during startup and check that bakes yield and streaming resumes. Check cached Move and Escape for the foreleg, nested toe, ear cup, trunk and head. Add and subtract, move Head, undo the move and the cut, then redo the cut. Check cached previews after each brush history change. Grab, immediately return to Model, check Head and Foreleg again, then save and reload.

For the part-local test, use the fixed 1280 × 720 camera. The check paints from both sides of the mirrored pair, rejects a forehead stroke targeting Ear, and mixes local Grab, model transforms, history, a World dab and project round-tripping.

```sh
node scripts/web_smoke.mjs --url 'http://127.0.0.1:8120/?studio=elephant&perf=1' --shape-studio elephant --part-sculpt --width 1280 --height 720 --out /tmp/part-sculpt.png
node scripts/web_smoke.mjs --url 'http://127.0.0.1:8120/?studio=elephant&perf=1' --shape-studio elephant --part-sculpt --touch --width 390 --height 844 --out /tmp/part-touch.png
```

For the post-Grab regression, run both targets in a WebGPU Chrome test profile. The World case presses Add immediately after three large Grabs and checks the live patch through publication. Head applies ten large Grabs, then checks the local layer and publication. Both record unpressed cursor picks and save held, released and published images. Compare the forehead in all three images. The spot should survive release even if surrounding detail is still refining.

```sh
for target in world head; do
  node scripts/web_smoke.mjs --port 9382 --url 'http://127.0.0.1:8120/?studio=elephant&perf=1' \
    --shape-studio elephant --grab-followup "$target" --width 1280 --height 720 --out "/tmp/grab-$target.png"
done
```

To check part detail, apply a large Head Grab and immediately add a dab, then drag the head after refill. This test checks the preview at press, release, coarse publication and retirement. It then moves Head again and dabs before publication. Compare the brows, nostrils and trunk folds in the captures. The timings include screenshot overhead.

```sh
node scripts/web_smoke.mjs --port 9382 --url 'http://127.0.0.1:8120/?studio=elephant&perf=1' \
  --shape-studio elephant --grab-followup head --head-detail --width 1280 --height 720 --out /tmp/head-detail.png
```

To measure bake pacing, this variant sweeps the cursor after each of five large Head Grabs, adds a dab and waits for publication and fine refill. It reports browser animation-frame gaps, CPU stream and admission times, and the number of GPU batches and completed preview grids. It avoids screenshot readback during the timing window.

```sh
node scripts/web_smoke.mjs --port 9382 --url 'http://127.0.0.1:8120/?studio=elephant&perf=1' \
  --shape-studio elephant --grab-followup head --bake-pacing --width 1280 --height 720 --out /tmp/head-bake.png
```

Use `--pulls 5`, `--pulls 10` or `--pulls 20` with that command. Omit `--bake-pacing` to replay the gestures without the intervening cursor sweeps and capture the held dab, release and publication. Use `--warm-part` to wait for the base atlas before the first pull. Add `--surface-detail` to a paced run to capture the held dab and moved Head against their settled views and check undo and redo. Exclude screenshot runs from timing comparisons. Use `--dump-pulls` to save the model at the end of the pulls for reproduction.

With `?perf=1`, the `part-cache` event reports the ready brick count and atlas bytes. Its duration covers only the last submission. The replay logs milliseconds from its first animation frame to this event. The `part-warp-cache` event reports the run length, largest probe error, transfer size and installation status. A zero-length result means the worker declined the approximation. For `local-sculpt` samples during a gesture, `gridSide > 0` means a temporary sampled grid. With `gridSide = 0`, `cachedBricks = 1` identifies the local brickmap path. Otherwise the program evaluates geometry directly. The `part-surface` event reports the number of records baked, total tiles and bytes per generation. Its duration measures CPU submission time. The last batch sets `ready=1`. A cache event with `upgraded=1` replaced a released grid. On a render or `local-sculpt` event, `surfaceEdits` is the number of baked records actually used by that preview. The replay logs each sample as `[gridSide, ms, cachedBricks, surfaceEdits]`.

With `?perf=1`, inspect `selection-plan` for worker latency, spacing and interior page counts. Use `selection-bake` for batches, atlas bytes and submission of the final batch (`ready=1`). Ordered programs report zero baked bricks, program bytes and the reference voxel spacing used for tracing tolerances. The `selection-handoff` event records the target revision, whether the plan was accepted and how many local bricks were reused. A `model-preview` event with `cached=1` and `gridSide=0` uses only a pose update. Other samples report the adaptive `gridSide` and `budget`.

To measure the cost of smooth brush history, run this with a local editor server and a test Chrome instance listening on the specified debugging port.

```sh
node scripts/web_smoke.mjs --port 9382 --url 'http://127.0.0.1:8120/?studio=elephant&perf=1' \
  --shape-studio elephant --brush-drag-bench --width 1280 --height 720 --out /tmp/brush-drag.png
```

This optional benchmark creates a fresh elephant, alternates ten smooth Add and Subtract strokes across the face and cancels each Head drag. It crosses the former 128-dab boundary, applies a cheek Grab and repeats the final drag. It checks cache use and reports preparation time, program bytes, submitted pose updates per second and trace height. Compare runs at similar dab counts because input timing affects spacing.

## Deferred design idea

Explore agent-generated controls attached to a selection. For example, a grille could offer hole diameter, spacing and row count with a constraint that keeps the holes circular. A dial could offer alternative grip patterns. Use declarative controls bound to validated model parameters and the same preview, apply and undo flow. The first version uses only fixed editor controls.

### Live brush benchmark

Run these against the local editor and a WebGPU Chrome instance with remote debugging enabled. Append `&perf_live_dabs=0` to the URL for the direct path or `&perf_progressive_cells=1` to force a coarse-first handoff when possible.

```sh
for scene in 'model=elephant&mode=sculpt' 'scene=sculpt'
do
  node scripts/web_smoke.mjs --port 9222 --width 1280 --height 720 \
    --url "http://127.0.0.1:8120/?perf=1&$scene" --live-dab-bench \
    --out "/tmp/brush-${scene%%=*}.png"
done
```

The test drives three 120-pixel drags. It checks that a held stroke changes the preview before any revision is queued, all dabs publish together and the overlay retires. It also checks two fast mirrored strokes, undo and redo, and a single stroke crossing the 256-dab staging capacity. Compare the held and settled screenshots for shape changes.

`dab-preview` records accepted samples. `dab-to-submit` measures pointer timestamp to the first submitted frame containing the dab. Several interpolated samples can share one frame. `stamp-to-submit` and `edit-to-submit` measure committed revisions and include time spent holding a live stroke. The direct baseline uses `stamp-to-submit` for feedback. `presentHz` includes blits of unchanged geometry. These timings exclude display scanout.
