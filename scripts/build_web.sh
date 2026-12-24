#!/usr/bin/env bash
# Build the browser viewer into web/pkg and optionally serve it.
#
#   scripts/build_web.sh            # release wasm + wasm-bindgen bundle
#   scripts/build_web.sh --dev      # faster compile, much slower runtime
#   scripts/build_web.sh --serve    # build, then serve web/ on :8080
#   scripts/build_web.sh --locked   # use Cargo.lock without updating it
#
# Requires the wasm32-unknown-unknown target and wasm-bindgen-cli 0.2.100
# (the version pinned by wgpu's wasm-bindgen dependency).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

profile="release"
serve=0
cargo_args=(build -p sdf-web --target wasm32-unknown-unknown)
for arg in "$@"; do
  case "$arg" in
    --dev) profile="dev" ;;
    --serve) serve=1 ;;
    --locked) cargo_args+=(--locked) ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if ! command -v wasm-bindgen >/dev/null 2>&1; then
  echo "wasm-bindgen-cli not found (cargo install wasm-bindgen-cli --version 0.2.100)" >&2
  exit 1
fi

echo "==> cargo ${cargo_args[*]} --profile $profile"
cargo "${cargo_args[@]}" --profile "$profile"

if [[ "$profile" == "release" ]]; then
  artefact="target/wasm32-unknown-unknown/release/sdf_web.wasm"
else
  artefact="target/wasm32-unknown-unknown/debug/sdf_web.wasm"
fi

echo "==> wasm-bindgen $artefact -> web/pkg"
rm -rf web/pkg
wasm-bindgen --target web --out-dir web/pkg "$artefact"
cp web/sculpt_ui.js web/projects.js web/project_store.js web/shape_studio.js web/shape_worker.js web/model_*.js web/pkg/
# Keep the small previews in the loaded module graph. An open tab can
# still show Examples after Pages removes its release directory.
python3 - <<'PY'
import base64, json, pathlib

images = {
    p.stem: "data:image/webp;base64," + base64.b64encode(p.read_bytes()).decode()
    for p in sorted(pathlib.Path("web/examples").glob("*.webp"))
}
pathlib.Path("web/pkg/example_thumbnails.js").write_text(
    "export default " + json.dumps(images) + ";\n"
)
models = {p.stem: json.loads(p.read_text()) for p in sorted(pathlib.Path("web/models").glob("*.json"))}
pathlib.Path("web/pkg/shape_examples.js").write_text("export default " + json.dumps(models) + ";\n")
PY

# Cache-bust the module and wasm URLs. A normal reload otherwise reuses the old
# cached bundle after a rebuild, leaving new HTML wired to old wasm behavior.
version="$(python3 -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()[:16])' web/pkg/sdf_web_bg.wasm)"
printf '{"version":"%s"}\n' "$version" > web/pkg/build.json

if [[ "$serve" == "1" ]]; then
  port="${PORT:-8080}"
  echo "==> serving web/ on http://127.0.0.1:${port}/"
  exec python3 -m http.server "$port" --directory web
fi

echo "==> bundle ready: web/index.html (serve web/ over HTTP; file:// will not work)"
