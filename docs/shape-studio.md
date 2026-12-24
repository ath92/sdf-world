# Shape studio

Shape studio bridges local agent work and the browser sculpting workspace. Codex can author a model from text or reference images, render it, measure errors and revise the source. The [model editor](model-editor.md) can optionally connect to a signed-in local Codex CLI for chat. Its modeling, inspection and optimization tools run locally.

## Open a model

The [microphone](http://127.0.0.1:8080/?model=microphone) opens directly in the sculpting editor. Use `?model=<example>` to create a fresh local project from a bundled model. After it saves, bookmark the resulting project URL to return to your edits in the same browser.

Run `./scripts/build_web.sh --serve`. Choose **Shape studio** on the opening screen or in the project menu. Try the [rover](http://127.0.0.1:8080/?studio=rover) or [elephant](http://127.0.0.1:8080/?studio=elephant) on the default port. Use **Import JSON** for a new file without rebuilding.

1. Choose clay, silhouette, normals, depth or a central section. All four orthographic views use the same world-space span and origin. This inspection worker samples the authored field independently of WebGPU.
2. Click a surface in a full projection to read its world position and normal and select the strongest contributing root part. Use **Show** to isolate individual parts, including nested cutters. Select a numeric path and use **Set**, or edit the source and press **Preview**.
3. For fitting, select a parameter and supply a square, aligned white-on-black silhouette in the chosen view. The browser samples it at 96 × 96. Cyan shows missing volume and orange shows excess. **Search ±** sets the interval around the current value in its own units. **Fit selected value** tries six rounds. Inspect other views for regressions. Use the [CLI](shape-cli.md) or browser API to fit multiple parameters and views together.
4. **Create sculpture** builds a separate local project. Switch to **Sculpt** for Add, Subtract, Grab and symmetry. **Save JSON** exports the parametric construction. **Export .sdfworld** also preserves manual work, view and settings. Reopen Shape studio from a parametric project to make another variant. **Keep brush edits** retains dabs and Grab maps at their original world coordinates. Large changes can leave those strokes detached, so inspect the result. The preview always shows the underlying construction.

## Authoring recipe for agents

Start with a centered object roughly 8–10 units tall or wide. Y is up, the front camera is on +Z and X points right. A 384-pixel image spanning 12 units gives 32 pixels per unit. For a front-view pixel center (i, j), use x = (i + 0.5 − 192) / 32 and y = (192 − j − 0.5) / 32. In the right-side view, screen right is −Z. See [all camera conventions](shape-cli.md).

1. State the intended silhouette, proportions, symmetry and hidden-side assumptions. Give each significant mass a durable name. Block out the largest volumes first and save the draft.
2. Use the [local tool](shape-cli.md) to render front, side and top. Use `bounds` to check scale, `probe` to identify a contributing root, and `isolate` to inspect a feature or a cutter in place. Correct global proportions before fine details.
3. Place cuts inside a group to keep them local. Use shared reflections for intended symmetry. Keep independently posed limbs separate. Add small blends at attachments. Check negative spaces and sections.
4. Fit only parameters constrained by the reference views. For a photograph, first estimate camera and framing and prepare a silhouette if suitable. The current fitter assumes registered orthographic views. One image leaves hidden geometry uncertain.
5. Check at least one new angle. If a separate target exists, evaluate depth and normals on shared hits as well as silhouette overlap. Inspect the result in WebGPU, especially near thin parts and small grooves. Deliver the JSON plus previews and any remaining assumptions.

A reusable Codex request:

> Build a seated baby elephant in SDF World from this description. Use the shape program in docs/shape-studio.md and the local CLI. Keep ears mirrored and the head independently poseable. Inspect clay and silhouette renders from front, side and three-quarter views, then refine the model. Save an editable JSON file and a final preview. No API credentials.

### Program format

A program is data. No user-provided script runs in the viewer. This small example has a hollow body and a handle attached to its side.

```json
{
  "version": 1,
  "parts": [
    {"id":"cup","shape":"group","parts":[
      {"id":"body","shape":"cylinder","radius":2.2,"half_height":2.4},
      {"id":"inside","shape":"cylinder","radius":1.95,"half_height":2.4,"center":[0,0.3,0],"op":"cut"}
    ]},
    {"id":"handle","shape":"sweep","points":[[2.2,1.3,0,0.22],[3,1.3,0,0.22],[3.6,0.7,0,0.22],[3.6,-0.7,0,0.22],[3,-1.3,0,0.22],[2.2,-1.3,0,0.22]],"blend":0.12}
  ]
}
```

| Shape | Local parameters |
| --- | --- |
| sphere | `radius` |
| ellipsoid | `radii: [x,y,z]`, evaluated as a conservatively scaled sphere |
| box | `half: [x,y,z]`, optional `round` up to the shortest half extent |
| cylinder | `radius`, `half_height`, axis Y |
| torus | `major`, `minor`, axis Y |
| capsule | `a`, `b` (xyz endpoints), `radius` |
| sweep | `points: [[x,y,z,radius], ...]`, 2–32 knots, piecewise linear |
| group | `parts`, evaluated in local order before the group transform |

Every part has a globally unique `id` of 1–64 ASCII letters, digits, hyphens or underscores. Optional `rotate` is [x,y,z] degrees around fixed parent axes in that order, then `center` translates the result. Optional `mirror` is a string such as `"x"` or `"xz"` reflecting the transformed part across parent coordinate planes. `op` is `add` by default, or `cut` or `intersect`. `blend` is the smoothing radius, zero by default. Each list must begin with an additive part. Its first blend has no effect. All root edits share the ordinary sculpting revision and bake path.

For repeated features, add a local grid to a primitive, for example `"grid":{"count":[25,1,25],"pitch":[0.1,3.3,0.18]}`. The [microphone grille](../web/models/microphone.json) staggers two such cylindrical cutters. Each axis uses an odd count from 1 to 255, with at most 65,536 cells in total. The primitive must fit inside the centered cell. Pitch ranges from 0.001 to 48. All copies share geometry and pitch parameters, while counts are fixed in the layout. The grid is applied before rotation, translation and reflection.

Limits include 256 KiB of JSON, 256 parts, eight nested groups, 64 cumulative child slots along a group path, 512 expanded primitives, minimum dimensions of 0.001 and root edit bounds within ±12. Tapered spans approximate changing radii using four capsules and a cap, so sharp changes can show steps. A model passing validation may still exceed a device's rendering budget.

## Browser API and parameter layout

`window.sdfShapes` is a local JavaScript API. Inspection calls return promises. Use a disposable project for experiments. Only `create` changes the active project and saves a new copy.

```js
const api = window.sdfShapes
const model = api.example('rover') // or api.current() for the open parametric project
const layout = await api.layout(model)
const variant = await api.patch(model, {'head.center.1': 2.1})
const pixels = await api.render(variant, {view:'front', mode:'clay', size:256, span:12})
const surface = await api.probe(variant, 'front', 0.5, 0.34, 12)
const distances = await api.sample(variant, [[0,0,0], [1,2,0]])
await api.create(variant, {name:'Raised head'})
```

`render` returns row-major RGBA8 and accepts an optional `part`. `sample` returns scalar field values. `probe` accepts top-left normalized image coordinates and returns a hit or null. Its signed weights differentiate the final Boolean fold with respect to the root operand values at that point. A hard tie chooses the earlier operand. These local weights do not differentiate visibility or pixels. `fit(model, {masks, variables, span, rounds})` accepts masks with `view`, `size` and row-major 0/1 `hit` arrays. Variables have `path`, `min` and `max`. The result includes `model`, `before` and `after` mean silhouette IoU. `cancel()` terminates pending API worker jobs.

[Model](../crates/sdf-core/src/model.rs) exports discrete topology and a dense vector of f64 values. Each preorder part stores its parent index, shape, operation, reflection axes, start and count. The parallel names use stable paths such as `ear.center.0` and `trunk.points.2.3`. Implicit defaults occupy slots. Mirrored instances share source slots. Rebuild slot mappings after structural changes. Use `bind_values` for repeated trials with fixed topology. The source layout stays fixed when a blend reaches zero or a sweep changes taper, even if the compiled evaluation instructions change. A future differentiable backend should consume this source layout directly. The current optimizer uses bounded coordinate search. It has no image gradients and does not infer a program from raw images by itself.

## Reproducing the trials

A subagent created [the seated elephant](../web/models/elephant.json) from a text description. A separate subagent received three neutral 384 × 384 orthographic PNGs of Pip, the camera axes and span 12. It was instructed to leave the original builder and all other views unseen. It measured the images, authored [the rover](../web/models/rover.json), rendered candidates and refined parameters against those three views. The hidden oblique comparisons ran separately after modeling. This controlled synthetic task uses the same primitive family and renderer for both sides.

```sh
cargo build --release -p sdf-core --example shape
shape=target/release/examples/shape
mkdir -p review/references
for view in front side top; do
  "$shape" render sculpt_rover "$view" clay "review/references/$view.png" 384 12
done
"$shape" compare sculpt_rover web/models/rover.json front,side,top,three-quarter,rear-quarter 384 12
```

| View | Silhouette IoU | Depth error p95 (world units) | Normal error p95 |
| --- | ---: | ---: | ---: |
| Front | 99.79% | 0.0194 | 4.25° |
| Right | 99.84% | 0.0209 | 4.63° |
| Top | 99.91% | 0.0135 | 2.98° |
| Held-out three-quarter | 99.73% | 0.0199 | 4.10° |
| Held-out rear-quarter | 99.74% | 0.0181 | 2.64° |

Depth and normal errors use only shared hit pixels. The scores describe geometry in the CPU inspection tool. For the editor, use [the Chrome test setup](web-viewer.md#verification) with a fresh test profile. The following tests create local projects, exercise the worker, apply Add, Subtract and Grab, import an exported document, branch with a changed parameter and reload.

```sh
node scripts/web_smoke.mjs --url 'http://127.0.0.1:8080/?studio=rover' --shape-studio rover --out review/rover.png
node scripts/web_smoke.mjs --url 'http://127.0.0.1:8080/?studio=elephant' --shape-studio elephant --touch --out review/elephant.png
```
