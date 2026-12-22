# Project direction

SDF World is a web-first application for interactive 3D sculpting with signed distance fields. Treat the browser sculpting workspace (`sdf-web`, Wasm + WebGPU) as the primary product target when prioritizing features, architecture, and performance work. Prioritize brush interactions, surface quality, materials, and the desktop and touch sculpting experience. Large-world scenes are renderer demos and stress tests.

Use representative browser sculpting workloads and measurements to judge product performance, including repeated Add/Subtract strokes, Grab previews and commits, symmetry, growing edit history, and camera navigation around sculptures. Consider startup, input responsiveness, frame pacing, edit latency, visible fine-detail coverage, and memory where relevant. The native Rust viewer (`sdf-app`) remains relevant for development, profiling, and renderer verification. Use native results as reference data and validate browser performance claims in the browser.

See [the README](README.md) for the project direction and [the browser viewer notes](docs/web-viewer.md) for profiling and measurements.
