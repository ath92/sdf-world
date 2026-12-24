# Modeling in the sculpt editor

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
- **Sculpt** restores the brush dock and keeps the selected part in chat. Brushes affect the whole field. Model edits keep existing brush strokes and Grab deformations in world space, so large moves can leave them behind. Undo and redo cover both kinds of edits during the session.
- For clay or baked examples without a parts tree, describe a new object in chat. Review its thumbnail and choose **Create project** to open a separate editable model.

## Live transforms

Select **Gain control** and drag the Y handle up over the microphone grille. The knob and grille should both retain fine detail. Try moving **Perforated grille** itself to see the housing underneath.

Try **Gain control → Thumb dish** to move a cutter. The old depression fills in and the new one follows the handle. Select **Dial** instead and the dish stays in place. Under **Perforated grille**, move **Front and back even** to shift one array of holes or **Metal screen trim** to change the intersection.

The geometry worker follows the selection through its ancestor groups, preserving operation order. It splits the result into a stationary remainder and a moving term. Independent unions need two sparse brickmaps. Hard cuts and intersections can add a third.

- The local map holds the selected part. Move, Rotate and uniform Scale transform the ray into this field. Groups carry their internal cuts, blends and arrays with them.
- The world-space patch restores the stationary remainder where the previous result must be hidden. For a moving cutter this covers the stationary target, so dragging the cutter away restores the original solid. Otherwise the patch covers the selected part’s old footprint. The published world clipmap supplies the rest of the scene.
- The optional mask holds the stationary operand. The renderer evaluates the intersection, the moving part minus the mask, or the mask minus the moving part. It traces both grids together and flips the normal on cut faces. Uniform interior cells use a signed page entry without allocating a sampled brick. This distinguishes solid material from empty space deep inside a part.

The maps target the finest clipmap spacing at selection time. Up to four independent 8³ bricks share one RGBA16Float slot. The atlas holds up to 65,536 sampled bricks and uses at most 68 MiB for two maps or 70 MiB for three, including page tables. The GPU prepares up to 1,024 bricks per batch. Very large or dense selections can use coarser spacing. Scaling up magnifies the cached samples until the scaled part has been resampled.

You can drag the same selection again immediately after release. For a rigid cutter transform the target stays fixed, so the renderer can reuse the entire atlas. Otherwise the current atlas stays paired with its world revision while a second atlas prepares the next footprint. Move and Rotate copy the local bricks and their page table on the GPU. Scale also resamples the part at its new size. Successive gestures use the cumulative scale relative to the live atlas. Escape restores the last accepted pose. The two atlases can temporarily use up to 140 MiB together.

The renderer switches the world and selection together when both are ready. If the world publishes coarse coverage first, the selected part stays visible from the cache until its fine cells return. Changing the selection or switching to Sculpt cancels the replacement. If preparation fails or takes over three seconds after the world is ready, publication proceeds and the adaptive path remains available.

The adaptive preview handles input immediately while the maps are being built. A held drag switches to the cached pose automatically when ready. The adaptive path also handles moving a mirrored selection or a child of a mirrored group, smooth blends that depend on the selection, and models with sculpt strokes or explicit materials. **Perforated grille → Wrap left 0 even** is a mirrored cutter that exercises this fallback.

The adaptive path consumes the newest sample per available frame. It reuses the Grab volume to sample the candidate SDF over the old and new bounds of the affected root. Its grid targets one sample per 2.5 screen pixels with 36–96 samples along its longest axis. Its work budget drops on GPU backpressure or repeated slow frames and grows after 20 smooth frames. Fine features can soften and repeated cuts too small for the grid are temporarily suppressed. The source retains every cutter.

On release the editor holds the final pose while the worker and renderer update affected bricks. If another drag finishes first, the editor keeps each undo step and can skip intermediate bakes. Intersections, structural changes, proposal review and insufficient atlas space can still require a full rebuild. With `?perf=1`, pair `model-preview` and `present-submit` by frame number to measure pointer event to frame submission. A stream event with `publishedEdit` marks publication. Fine detail may continue to refine afterward.

## Local bridge

Only sending a message contacts Codex. The loopback server checks Host, Origin, content type and size and accepts one proposal at a time. It sends the prompt, selected ID, parametric source and up to six recent exchanges through a temporary, read-only `codex exec` session with shell tools disabled. Brush data, camera frames and the project gallery are excluded. Responses use a fixed schema for set, scale, append and remove. The editor validates geometry through the existing Rust [shape program](shape-studio.md) before previewing it. A response for an older project or changed source cannot replace the current model.

## Regression check

The microphone test uses a fixed proposal in place of a live request. The desktop run checks a stationary drag during preparation, a prepared knob drag without new bakes, immediate repeat drags before and after the atlas swap, rigid cutter reuse, a grille cutter array, an intersection, a nested dial with a later cut, the adaptive grid for a mirrored cutter, cancellation and Undo. It saves live screenshots of the cached cases. With `?perf=1`, inspect `selection-plan` for worker latency, spacing and interior page counts and `selection-bake` for batches, atlas bytes and submission of the final batch (`ready=1`). `selection-handoff` records the target revision, whether the plan was accepted and how many local bricks were reused. A `model-preview` event with `cached=1` and `gridSide=0` uses only a pose update. Other samples report the adaptive `gridSide` and `budget`. With a local Chrome debugging endpoint on port 9222, run the following command and repeat with `--touch --width 390 --height 844` for compact controls.

```sh
node scripts/web_smoke.mjs --url 'http://127.0.0.1:8120/?studio=microphone&perf=1' --shape-studio microphone --out /tmp/microphone.png
```

## Deferred design idea

Explore agent-generated controls attached to a selection. For example, a grille could offer hole diameter, spacing and row count with a constraint that keeps the holes circular. A dial could offer alternative grip patterns. Use declarative controls bound to validated model parameters and the same preview, apply and undo flow. The first version uses only fixed editor controls.
