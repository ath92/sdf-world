# Local shape inspection and fitting

Build the local tool once from the repository root. It runs without a browser, API keys, or network calls. Rebuild when you change the Rust code. JSON edits take effect on the next invocation.

```sh
cargo build --release -p sdf-core --example shape
shape=target/release/examples/shape
mkdir -p review/study
"$shape" render sculpt_rover front clay review/study/reference.png 384 12
"$shape" render web/models/elephant.json three-quarter normal review/study/normals.png 256 10
```

The input is a [shape program](shape-studio.md) before manual sculpting. For rendering, sampling, overlays and comparison, a built-in name (`sculpt_rover`, `sculpt_portrait`, `sculpt_snow_cone`) also works. The built-ins have geometry but no editable parameter labels.

## Views and geometry

Use `render MODEL VIEW MODE OUT.png [size] [span]`. Each image is a square with the origin at its center. Defaults are 256 pixels and 12 world units across. Pixel centers are sampled once. Always keep the camera and span the same across revisions. Check for cropped geometry before interpreting a score.

| View | Camera direction from origin | Screen right | Screen up |
| --- | --- | --- | --- |
| `front` | +Z | +X | +Y |
| `side` | +X | −Z | +Y |
| `left` | −X | +Z | +Y |
| `back` | −Z | −X | +Y |
| `top` | +Y | +X | −Z |
| `bottom` | −Y | +X | +Z |
| `three-quarter` | (1, 0.6, 1) | camera right | projected +Y |
| `rear-quarter` | (−1, 0.6, −1) | camera right | projected +Y |

Use `clay` for shaded form, `normal` for world-space normals, `depth` for a grayscale preview with nearer surfaces brighter, `mask` for a white silhouette on black, and `section` for a slice through the origin parallel to the image plane. The renderer evaluates the CPU field directly. It does not predict clipmap detail or frame rate. Sphere tracing stops after 256 steps per ray. Thin features, very elongated primitives and grazing rays can be missed. Verify the final result in the browser.

```sh
"$shape" params web/models/elephant.json
"$shape" sample web/models/elephant.json 0 1 0
"$shape" probe web/models/rover.json front 0.5 0.34 12
"$shape" bounds web/models/elephant.json ear
"$shape" isolate web/models/elephant.json ear review/study/ear.json
"$shape" patch web/models/elephant.json review/study/variant.json ear.center.0=2.5 head.rotate.2=3
"$shape" compare web/models/elephant.json review/study/variant.json front,side,three-quarter 128 10
```

- `params` lists stable parameter names and current values. Arrays use zero-based indices.
- `layout` exports the hierarchy, per-part offsets, parameter names and a dense vector of values. The fitter resolves names to vector slots once, then varies only the selected slots.
- `sample` reports the field at a world-space point and the ordered effect of each root edit. Negative means inside. Magnitude is not necessarily Euclidean distance after transforms or blends.
- `probe MODEL VIEW U V [span]` returns a surface position, world normal and signed root operand contributions, or `null` on a miss. Use normalized image coordinates with the origin at top left. For pixel (x,y) in an N-square image use ((x+0.5)/N, (y+0.5)/N). Negative contributions identify cutters.
- `bounds MODEL [PART]` reports conservative world-space axis-aligned bounds, including any mirrored copies and blend margin.
- `isolate` extracts a named part in its ancestor frames. Use it to inspect a cutter by itself.
- `patch` checks all assignments together before writing a new shape program. Keep the input as a checkpoint.
- `compare` reports silhouette intersection over union (IoU), the number of shared hit pixels, and 95th-percentile absolute depth error (world units) and normal angle (degrees) on those pixels using the harness metrics. With no shared hits the latter two values are null. Two completely empty masks have IoU 1, so check the common pixel count.

## Fit a shape to reference masks

The following reproducible trial starts with an ellipsoid, then deliberately changes two parameters. Use the same steps with real masks from a front and side drawing. Supply square PNGs with opaque white foreground on black or transparent background, aligned to the same orthographic frame. The decoder thresholds the red or grayscale channel and alpha at 128. It does not segment photographs or estimate camera poses.

```sh
cd review/study
shape=../../target/release/examples/shape
cat > target.json <<'JSON'
{"version":1,"parts":[{"shape":"ellipsoid","id":"head","radii":[2.4,3.2,2.1]}]}
JSON
"$shape" patch target.json seed.json head.radii.2=1.1 head.center.0=0.6
"$shape" render target.json front mask front.png 128 8
"$shape" render target.json side mask side.png 128 8
cat > settings.json <<'JSON'
{
  "span": 8,
  "rounds": 8,
  "masks": {"front": "front.png", "side": "side.png"},
  "variables": [
    {"path": "head.radii.2", "min": 0.5, "max": 3.5},
    {"path": "head.center.0", "min": -1, "max": 1}
  ]
}
JSON
"$shape" overlay seed.json side side.png before.png 8
"$shape" fit seed.json settings.json result.json
"$shape" overlay result.json side side.png after.png 8
"$shape" compare target.json result.json three-quarter,rear-quarter 256 8
```

Gray is shared area, cyan is missing geometry, orange is excess geometry. The trial fits only the two named variables. Compare the two oblique views separately to check generalization.

Mask paths are relative to the settings file. Each variable must start inside its finite bounds. Use 1–8 nonempty masks, 1–64 unique variables and 1–16 rounds. Start with small masks (64–128 pixels) and a few controls. Each round tries up to two candidates per variable per view, starting at half the specified range and halving the step each round. The optimizer keeps only strict improvements to mean per-view IoU. This local, derivative-free search can stall on pixel plateaus or when the starting silhouette misses the target entirely. Try improving the blockout first. The objective accepts a fixed topology and named continuous values, allowing the search strategy to be replaced independently. Gradients are not implemented.
