# Web-portability contract and decision log

**Decision** — Interactive sculpting in the browser application (`sdf-web`, Wasm + WebGPU) is the primary product target. Apple Silicon/Metal remains the native verification target, and `sdf-app` provides native debugging and profiling. Use the sculpting workloads in [the browser viewer notes](docs/web-viewer.md#sculpt) to validate product performance.
**Verification scope:** image and performance verification still runs on a Metal-capable Mac (native) plus headless Chrome for the web shell; there is no CPU-only or software-rasterizer verification pipeline.
**Status:** `ci/gate.sh` is the CPU smoke gate (wasm32 checks, naga validation, forbidden-native-API scan); Metal parity tests are run by `ci/metal_verify.sh`; `scripts/web_smoke.mjs` captures the browser viewer through DevTools.
**Purpose** — Define the WebGPU baseline and record how the renderer stays usable across browser capabilities.

> **Rule:** before adding a dependency, a GPU feature, a platform API, a shader, a threading primitive, a file-I/O path, or a memory-heavy data structure, check it against §1 and add a row to §3 if it is not clearly safe.

---

## 1. The contract

The core must build for `wasm32-unknown-unknown` and run on **baseline WebGPU**. “Baseline” means the default limits and core features, not optional extensions.

1. **CI builds wasm from day one.**
   - `cargo check --target wasm32-unknown-unknown` for `sdf-core`, `sdf-bake`, `sdf-teacher`, and `sdf-fast`.
   - Once the app shell exists: a `wasm-bindgen` build plus a headless WebGPU smoke test (Chrome/Playwright).
   - A crate that cannot compile to wasm must live in a feature-gated platform crate, never in the core.

2. **No native-only APIs in core crates.**
   - No `std::thread`, `std::fs`, `std::process`, `std::net`, `std::time::Instant`, or architecture-specific intrinsics in `sdf-core` / `sdf-bake` / `sdf-teacher` / `sdf-fast`.
   - Put them behind traits: `Platform`, `SceneIo`, `Clock`, `Parallel`, `Dialogs`.
   - Native implementations: `sdf-platform-native`. Web implementations: `sdf-platform-web`.

3. **WGSL only in the primary path.**
   - No CUDA, HLSL, or Metal Shading Language in the reference/fast renderer.
   - A native-only backend may exist as an optional optimization, but the primary path must have a WGSL implementation that passes the parity tests.

4. **WebGPU baseline features only.**
   - Allowed: compute shaders, storage buffers, `u32` atomics, indirect dispatch, 3D sampled textures, R8_UNORM / R16F / R32_UINT, uniform buffers, multiple bind groups.
   - Not allowed in the primary path: push constants, bindless/descriptor indexing, subgroups, f16 arithmetic, 64-bit atomics, sparse resources, mesh shaders, work graphs, hardware ray tracing.
   - Optional features may be used only behind a runtime `adapter.features` check, with a tested fallback. “It works on my GPU” is not a fallback.

5. **Budget to WebGPU defaults.**

   | Resource | Default limit | Plan budget |
   |---|---|---|
   | `maxTextureDimension3D` | 2048 | 512³ atlas; 1024³ only via cascades |
   | `maxStorageBufferBindingSize` | 128 MiB | Any single tape/scene/brick binding ≤128 MiB; split if larger |
   | `maxBufferSize` | 256 MiB | No single buffer >256 MiB |
   | `maxStorageBuffersPerShaderStage` | 8 | Pack tape/scene/meta/tree into ≤8 bindings |
   | `maxStorageTexturesPerShaderStage` | 4 | Prefer sampled textures; avoid storage-texture dependence |
   | `maxComputeInvocationsPerWorkgroup` | 256 | 4³ = 64 threads, each handling 8 brick samples; never 512 |
   | `maxComputeWorkgroupStorageSize` | 16 KiB | Keep shared memory small; don’t cache a full brick |
   | `maxBindGroups` | 4 | Design 4 groups: uniforms, tape/scene, bricks, materials |
   | `maxTextureArrayLayers` | 256 | 2D-array fallback must tile, not use >256 layers |

   Acceleration structures: ≤512 MB total; one 512³ R8/R16F atlas (128/256 MB); no multi-GB brickmaps.

6. **Async-first GPU code.**
   - `request_adapter` / `request_device` / pipeline creation are async. Don’t block the event loop.
   - Native binaries/tests may use a small `block_on`; the editor path and web path must be async.
   - Use `wasm-bindgen-futures` on web; keep the core’s GPU layer runtime-agnostic.

7. **Platform-neutral scene I/O and time.**
   - `SceneIo` trait: native = files/dialogs; web = File System Access API / OPFS / fetch / download+upload.
   - `Clock` trait: native = `std::time::Instant`; web = `web-time` (or `performance.now()`).
   - No OS-specific paths, registry keys, menus, tray icons, or clipboard APIs in the editor core.

8. **No silent exceptions.**
   - Any decision that violates this contract must be recorded in §3 with: why, the web impact, the fallback, and a removal/port plan.
   - If it cannot be ported, it must be optional and the fallback must be covered by tests.

---

## 2. Feature whitelist / denylist

| Category | Use freely (baseline) | Needs a fallback or avoid |
|---|---|---|
| Compute | compute shaders, storage buffers, `u32` atomics, indirect dispatch, workgroup ≤256 | subgroups, 64-bit atomics, push constants, bindless, mesh shaders, work graphs, HW ray tracing |
| Textures | 3D sampled textures ≤2048, R8_UNORM, R16F, R32_UINT, 2D arrays ≤256 layers | 3D storage textures (unless verified), sparse textures, >2048 3D, >256 array layers |
| Buffers | storage ≤128 MiB/binding, ≤8 storage buffers/stage, uniform buffers | >128 MiB single binding, >8 storage buffers, >256 MiB buffer |
| Shading | f32 WGSL, manual trilinear, shared-memory reductions | f16 arithmetic, dual-source blending, subgroup ops, bindless material textures |
| Timing | CPU timers, frame counters | GPU timestamp queries (optional), GPU clock |
| Platform | `wgpu`, `winit`, `egui`, `web-time`, `wasm-bindgen` | `std::thread`, `std::fs`, `std::process`, native dialogs/menus, `std::time::Instant` |
| Ray tracing | software brickmap traversal | Native hardware RT (Metal RT / DXR / Vulkan RT / OptiX) in the primary path |

---

## 3. Decision log

Statuses: **Safe** = no extra work; **Watch** = needs a fallback or discipline; **Blocker** = cannot be in the primary path as-is.

| # | Decision | Native temptation | Web impact | Guardrail / fallback | Status |
|---|---|---|---|---|---|
| 1 | Apple Silicon/Metal, Rust + `wgpu` | Apple only for v1 | Core must stay wasm-clean for the later port | This contract + wasm check | **Active** |
| 2 | 8³ brickmap, 7³ cells, 448³ effective, 512³ R8 atlas | Large atlas | Fits WebGPU defaults (512³ ≤2048; 128 MB texture) | Cap at 512³; cascades for more | **Safe** |
| 3 | 1024³ single atlas (future) | 1 GB texture | Memory/limit risk on browsers | Use 2–3 cascades; never ship a single 1 GB atlas | **Watch** |
| 4 | 3D texture atlas | Simple sampling | 3D **sampled** textures are core; 3D **storage** textures are not guaranteed | Bake into a storage buffer or 2D-array atlas; sample the 3D texture | **Safe with fallback** |
| 5 | GPU tape interpreter | Straightforward | Fine — it’s WGSL | Keep interpreter as the baseline; no native bytecode dependency | **Safe** |
| 6 | Optional WGSL codegen per tape | Faster | Pipeline creation can stall; async compilation needed | Async pipeline creation + tape-hash cache + interpreter fallback | **Watch** |
| 7 | Exact tape refine | Full tape per hit | Tape buffer may exceed 128 MiB at 100k primitives | Per-brick pruned tapes; split tape buffers; cap tape size | **Watch** |
| 8 | Native JIT / x86-ARM SIMD for the oracle | Very fast CPU | Wasm cannot JIT; intrinsics are not portable | Keep JIT optional and native-only; portable scalar/wasm-SIMD oracle is the reference | **Blocker in core** |
| 9 | `rayon` / `std::thread` | Easy CPU parallelism | Wasm threads need COOP/COEP + SharedArrayBuffer | `Parallel` trait: native rayon, web worker pool or single-thread; no `std::thread` in core | **Watch** |
| 10 | `std::fs`, native file dialogs | Easy | Browser sandbox; no direct paths | `SceneIo` trait; OPFS / File System Access / upload-download | **Watch** |
| 11 | `std::time::Instant` | Easy | Not available on wasm | `Clock` trait; `web-time` on web | **Watch** |
| 12 | Timestamp queries for profiling | Precise GPU timings | Optional WebGPU feature | CPU timers as baseline; feature-gated timestamps | **Watch** |
| 13 | Hardware RT / SVS | Fastest in JCGT | No standardized WebGPU ray-tracing API | Software brickmap is primary; Metal RT is an optional native backend only | **Blocker in primary** |
| 14 | 64-bit atomics | Large counters | Not baseline WebGPU | `u32` counters; split ranges; avoid | **Blocker** |
| 15 | Push constants | Fast uniforms | Not WebGPU | Uniform buffers | **Blocker** |
| 16 | Bindless / descriptor indexing | Flexible materials | Not baseline | Fixed bind groups + texture arrays | **Blocker** |
| 17 | f16 arithmetic | Bandwidth | Optional `shader-f16` | f32 math; R16F storage only | **Blocker** |
| 18 | Subgroups | Fast reductions | Optional | Workgroup shared-memory reductions | **Blocker** |
| 19 | 512-thread workgroups | Brixelizer-style brick bake | Max 256 invocations | 4³ = 64 threads, each handles 8 samples | **Safe** |
| 20 | >8 storage buffers/stage | Convenient | Default limit 8 | Pack tape/scene/meta/tree into fewer buffers | **Watch** |
| 21 | 3D texture >2048 | Higher res | Default limit 2048 | Cascades; 2D arrays | **Watch** |
| 22 | Per-frame GPU readbacks | Debug convenience | Stalls; expensive on web | Debug-only; async readback | **Watch** |
| 23 | Native crash reporting / telemetry | Useful | Different APIs on web | Optional platform crate; no-op fallback | **Watch** |
| 24 | Native snapshot readback: blocking `poll(Wait)` + `std::fs` | Simple UI-buffer capture | WebGPU mapping is async; blocking poll is a no-op; browser needs download/OPFS | Snapshot code is confined to the native `sdf-app` shell; a web shell uses async `map_async` and a download/OPFS sink. Core is unaffected. | **Watch** |
| 25 | GPU teacher headless readback: blocking `poll(Wait)` + `std::fs` | Simple CLI/test path | Same async mapping issue on web | `GpuTeacher::read_rgb` is harness-only; the app displays the native texture without readback. A web shell uses async readback + download. Core/shader remain portable. | **Watch** |
| 26 | Hosts supply an optional edit-planning `Executor` | `std::thread` in core | A host without workers advances a retained occupancy cursor within a count budget and can yield between calls | The desktop viewer passes `sdf-platform-native` to its renderer. Worker zero retains the warm planner between edits. | **Watch** |
| 27 | Hosts supply an optional monotonic `Clock` for deadlines and CPU timings | `std::time::Instant` in core | A web host can provide a monotonic clock independently of its executor. A host without a clock uses count budgets. | The renderer constructs deadlines from the stream’s clock. The native clock lives in `sdf-platform-native`. | **Watch** |

---

## 4. Review checklist

For every non-trivial decision, answer:

1. **Wasm:** does it compile for `wasm32-unknown-unknown`? If not, is it behind a platform feature?
2. **GPU feature:** does it use anything outside the baseline whitelist? What is the fallback, and is it tested?
3. **Limits:** does it exceed a default limit? Can it be split, tiled, or cascaded?
4. **Threads/files/time:** does it need a native-only API? Is it behind `Parallel` / `SceneIo` / `Clock`?
5. **Memory:** does it push the acceleration structure above 512 MB or a single binding above 128 MiB?
6. **Log:** if the answer to any of the above is “yes” or “not sure,” add a row to §3 with a fallback and a removal plan.

---

## 5. CI guardrails

Add these early; they are cheap and catch drift before it becomes a port:

- `cargo check --target wasm32-unknown-unknown` for all core crates. ✅ Phase 0 (`sdf-core`).
- `naga` validation of every WGSL shader (catches non-baseline syntax/features). ✅ placeholder plus the GPU teacher pipeline created by `sdf-gpu` tests.
- A `--features web` build of the app shell (winit/egui/wgpu compile for wasm). ✅ Phase 1+ — the web shell is its own crate (`sdf-web`) rather than a feature of the winit app.
- A limits test that asserts the plan’s constants: atlas ≤512³, workgroup ≤256, storage buffers/stage ≤8, single buffer ≤128 MiB, 3D textures ≤2048. ⏳ with the GPU resource layer.
- A grep/lint for `std::thread`, `std::fs`, `std::time::Instant`, `std::process` in core crates; allow only in `sdf-platform-native`. ✅ Phase 0 (`ci/gate.sh`).
- Headless Chrome WebGPU smoke test at low resolution. ✅ `scripts/web_smoke.mjs` (DevTools protocol, no Playwright dependency).
- Golden images on the reference Apple Silicon/Metal Mac. ✅ native CPU/GPU parity on 23 golden scenes (Phase 1); browser later.
- GPU parity test: CPU vs GPU RGB across the 23 golden scenes on Metal; a missing adapter is a configuration error for verification, not a supported skip. ✅ Phase 1.

---

## 6. Current debt

**Accepted blockers:** none.

**Web shell notes (2026-11-26):**

- `sdf-gpu` uses `web_time::Instant` (a `std::time` re-export natively), because `std::time::Instant` panics on Wasm. The host clock lives in `sdf-platform-web`. The browser uses a dedicated worker for eligible edit planning. Scene builds and camera planning still run on the main thread.
- The shell requests WebGPU default limits and picks the atlas side from them (512³ worlds, 384³ compact scenes).
- `Device::poll(Wait)` is a no-op on WebGPU; the bake relies on submission ordering. Blocking readback helpers stay on native-only paths.
- Click picking sphere-traces the authored field on the CPU (0–6 ms), avoiding the async G-buffer map. Live edits publish through the streaming clipmap; compact static scenes stay read-only. See [`docs/web-viewer.md`](docs/web-viewer.md).

**Open browser constraints**

- 1024³ atlas/cascade design (must not become a single 1 GB allocation).
- Per-brick pruned tape buffer sizing (must stay ≤128 MiB per binding or be split).
- Worker/parallel abstraction (must exist before CPU-side parallelism spreads).
- Scene I/O abstraction (must exist before the editor grows native file dialogs).
- Optional codegen path (must not become required for correctness).

If any of these becomes a hard dependency, record it above and add a port task to the milestone plan.
