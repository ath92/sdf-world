# Selective detail design and measurements

Both viewers render Large World through the regular clipmap. This note
records the earlier Large World refinement experiment, which kept railings,
bridges, and thin shells at 3.57 cm voxel spacing (25 cm bricks).
The tagged regions remain available to the standalone refinement benchmarks.
The native FBM world uses its own pinned detail floor, which can be disabled
with `SDF_SELECTIVE_DETAIL=0`.

## Representation and lifetime

`LargeWorld::detail_regions` records the bounds of the 136 edits in the thin
band without changing their geometry, order, or scene fingerprint.
`DetailPlan` expands each bound by one brick and partitions it into patches on
a fixed world lattice. Each patch has at most 64 bricks per axis. The planner
uses the **complete current scene** for occupancy; the shared active-edit baker
also evaluates the complete local CSG result. Cuts, intersections, terrain and
other objects within a patch therefore participate normally. Empty patch cells
mean known empty space, not permission to sample a coarse duplicate.

Overlapping patches share atlas slots by world brick coordinate. Fine slots
occupy a reserved tail of the existing atlas; the clipmap stream allocator sees
only the prefix, so recentering and delayed retirement cannot overwrite detail.
All tagged patches are baked before the constructor returns and remain resident
until the renderer is rebuilt. Viewer edits already rebuild the renderer, and
therefore rebuild the patches against the edited scene.

This first implementation deliberately pins the complete bounded thin band.
There is no distance-dependent activation or eviction, and consequently no
fine-patch streaming transition to hide. A larger/infinite world would need a
separate budgeted residency policy with prefetch and hysteresis; that is not
implemented here.

## Traversal

A stackless BVH locates the next fine patch interval along a ray. The renderer
traces the ordinary clipmap before that interval, the fine field inside it,
and resumes the ordinary clipmap afterward. Patches are authoritative for their
whole interval, including misses. Overlaps are safe because their lattice,
field, resolution and shared slots agree.

The ordinary traversal now selects the nearest hit across level shells. This
also fixes the case where an eye outside the fine cube previously preferred a
distant fine hit over a closer coarse occluder. Brick marching is clipped to the
requested interval so it cannot accidentally trace back into a fine patch.

## Cost and bounds

Default seed/density, existing 512³ atlas:

- 136 authored regions, 295 patches, 78,897 unique fine bricks.
- About 38.5 MiB of already-allocated atlas payload occupied by detail.
- 3.16 MiB of additional pointer maps plus about 28 KiB for the BVH.
- Hero eye: 177,416 total resident bricks, 67.7% atlas occupancy.
- Hero air: 148,265 total resident bricks, 56.6% atlas occupancy.

The constructor caps detail at 131,072 bricks and leaves at least 32,768 slots
beyond the initial coarse plan for streaming/retirement. It fails explicitly if
the tagged geometry exceeds that budget. This reserve is not a proof against
all future dense camera poses; the existing stream capacity check still applies.
No atlas enlargement or device-limit increase is needed for this scene.

Measured on the development Mac, Metal, 1280×720, 30 timed frames after three
warmup frames (wall time includes submission and a GPU completion wait):

| Pose | Baseline p50 / p95 | Refined p50 / p95 | Baseline / refined build |
|---|---:|---:|---:|
| hero_eye | 9.16 / 10.68 ms | 10.68 / 12.21 ms | 1.91 / 3.52 s |
| hero_air | 7.64 / 9.16 ms | 9.12 / 10.69 ms | 1.59 / 3.32 s |

A 180-frame viewer autopilot run at 8 m/s completed 88 recenters with zero
skips and no errors while the patches remained resident.

Build measurements exclude the common initial clipmap planning and include GPU
completion. These are static-pose measurements, not a streaming frame-rate
claim or a guarantee for slower devices.

## Runtime state and field edits (Phase 8)

`DetailPlan` is only the immutable startup layout. `DetailRuntime` retains it
with the authoritative per-patch map entries — including entries that are
currently `EMPTY_SLOT` — and a tile → patch index. An edit revision is projected
into each affected tile's 64³ domain; every changed world cell is planned and
baked **once** against the revision's active list, then all patch aliases that
cover it are updated with the same global slot (or `EMPTY_SLOT`) at commit. A
cut that removes the whole feature therefore leaves known-empty entries, which
continue to suppress the coarse fallback instead of revealing the source edit.

Fine slots and clipmap slots share one `SlotAllocator`: the initial fine slots
are allocated immediately after the dense clipmap range, so the startup map is
one dense prefix, and runtime replacements draw from the remaining pool. The
patch BVH layout and map offsets stay fixed for the loaded scene; publication
uploads only the touched map spans, together with the level pointer grids, in
one queue submission before the next trace. `DetailDelta` spans are validated
against the retained map before the level publish commits.

## Verification and remaining limits

The GPU regression places an 8 cm rail 25 m away, with a subtractive cut. The
teacher sees 260 fence pixels; the original clipmap sees zero; refinement sees
all 260. The same fixed-camera hit mask, depths and normals remain stable through
multiple incremental publications, including movement back toward the original
focus. Another regression checks nearer coarse occlusion from outside the fine
cube. CPU tests cover negative coordinates, overlapping patches, shared slots,
fully removed features, authored tags, and capacity failure.

```sh
cargo test -p sdf-core --test detail --test detail_runtime --test clipmap --test clipmap_stream
cargo test -p sdf-gpu --test clipmap_edits
cargo test -p sdf-gpu --test selective_detail --test clipmap --test clipmap_stream
cargo run --release -p sdf-core --example detail_counts
cargo run --release -p sdf-gpu --example selective_detail_measure -- /tmp/detail
```

This preserves thin features at near-field resolution; it does not make the
sampled field exact. Near-field waviness and subpixel aliasing remain. There is
no temporal antialiasing, general coarse/fine blending, adaptive error detector,
or change to the existing CPU streaming budget. Patch boundaries are fixed in
world space but may still show disagreement with neighbouring coarse fields.
The native viewer's HUD reports pinned patches and fine bricks separately
from level occupancy when rendering the FBM detail floor.
