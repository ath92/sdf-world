//! Local agent workbench. See docs/shape-cli.md.
use sdf_core::{EditList, Vec3, examples::sculpt_example, inspection, model::Model};
use serde_json::json;
use std::fs::{self, File};
use std::io::BufWriter;

fn save_png(path: &str, size: usize, rgba: &[u8]) -> Result<(), String> {
    let output = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
    let mut encoder = png::Encoder::new(output, size as u32, size as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())
}

const HELP: &str = "shape (see docs/shape-cli.md)
  render MODEL VIEW MODE OUT.png [size=256] [span=12]
  compare TARGET MODEL VIEW,VIEW [size=256] [span=12]
  params MODEL
  layout MODEL
  sample MODEL X Y Z
  probe MODEL VIEW U V [span=12]
  bounds MODEL [PART]
  patch MODEL OUT.json PATH=VALUE ...
  isolate MODEL PART OUT.json
  overlay MODEL VIEW MASK.png OUT.png [span=12]
  fit MODEL SETTINGS.json OUT.json
Use a JSON path or a built-in sculpt_rover, sculpt_portrait, sculpt_snow_cone for rendering, sampling and comparison.";

fn parse<T: std::str::FromStr>(input: &str) -> Result<T, String> {
    input
        .parse()
        .map_err(|_| format!("Invalid value '{input}'"))
}

fn model(path: &str) -> Result<Model, String> {
    Model::from_json(&fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)
}

fn load(path: &str) -> Result<EditList, String> {
    match sculpt_example(path) {
        Some(example) => Ok((example.build)()),
        None => model(path)?.compile(),
    }
}

fn save_model(path: &str, m: &Model) -> Result<(), String> {
    let mut json = serde_json::to_string_pretty(m).map_err(|e| e.to_string())?;
    // Whitespace alone can push a deeply nested program past the import limit.
    if json.len() > sdf_core::model::MAX_JSON_BYTES {
        json = m.to_json();
    }
    fs::write(path, json).map_err(|e| e.to_string())
}

fn dimensions(args: &[String]) -> Result<(usize, f64), String> {
    let size = args.first().map_or(Ok(256), |s| parse(s))?;
    let span = args.get(1).map_or(Ok(12.), |s| parse(s))?;
    Ok((size, span))
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    span: f64,
    rounds: usize,
    masks: std::collections::BTreeMap<String, String>,
    variables: Vec<inspection::Variable>,
}

fn read_target(view: &str, path: &std::path::Path) -> Result<inspection::MaskTarget, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut decoder = png::Decoder::new(file);
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let (width, height) = reader.info().size();
    if width != height || !(1..=1024).contains(&width) {
        return Err("Reference mask must be square, size 1..1024".into());
    }
    let mut bytes = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut bytes).map_err(|e| e.to_string())?;
    let channels = info.color_type.samples();
    let hit = bytes[..info.buffer_size()]
        .chunks_exact(channels)
        .map(|p| {
            let opaque = channels % 2 == 1 || p[channels - 1] >= 128;
            u8::from(opaque && p[0] >= 128)
        })
        .collect();
    Ok(inspection::MaskTarget {
        view: view.to_owned(),
        size: width as usize,
        hit,
    })
}

fn fit(src: &str, config: &str, dst: &str) -> Result<(), String> {
    let settings: Settings =
        serde_json::from_str(&fs::read_to_string(config).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let base = std::path::Path::new(config)
        .parent()
        .ok_or("Expected config path")?;
    let targets = settings
        .masks
        .iter()
        .map(|(view, path)| read_target(view, &base.join(path)))
        .collect::<Result<Vec<_>, _>>()?;
    let result = inspection::fit(
        &model(src)?,
        &targets,
        &settings.variables,
        settings.span,
        settings.rounds,
    )?;
    save_model(dst, &result.model)?;
    println!(
        "{}",
        json!({"mean_iou_before":result.before,"mean_iou_after":result.after})
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, src, view, mode, path, opt @ ..] if cmd == "render" && opt.len() <= 2 => {
            let (size, span) = dimensions(opt)?;
            let rgba = inspection::render(&load(src)?, view, mode, size, span)?;
            save_png(path, size, &rgba)
        }
        [cmd, target, src, views, opt @ ..] if cmd == "compare" && opt.len() <= 2 => {
            let (size, span) = dimensions(opt)?;
            let (a, b) = (load(target)?, load(src)?);
            let mut rows = Vec::new();
            for view in views.split(',') {
                let left = inspection::capture(&a, view, size, span, true, false)?;
                let right = inspection::capture(&b, view, size, span, true, false)?;
                let metrics = sdf_harness::compare_gbuffers(&left, &right);
                let common = left
                    .hit
                    .iter()
                    .zip(&right.hit)
                    .filter(|(l, r)| **l != 0 && **r != 0)
                    .count();
                rows.push(json!({"view":view,"iou":metrics.hit_iou,"common_pixels":common,
                   "depth_p95":(common>0).then_some(metrics.depth_p95),"normal_p95_degrees":(common>0).then_some(metrics.normal_p95_degrees)}));
            }
            println!("{}", json!({"size":size,"span":span,"views":rows}));
            Ok(())
        }
        [cmd, src] if cmd == "params" => {
            println!("{}", json!(model(src)?.parameters()));
            Ok(())
        }
        [cmd, src] if cmd == "layout" => {
            println!("{}", model(src)?.layout_json());
            Ok(())
        }
        [cmd, src, view, u, v, opt @ ..] if cmd == "probe" && opt.len() <= 1 => {
            let span = opt.first().map_or(Ok(12.), |s| parse(s))?;
            let hit = inspection::probe(&model(src)?, view, parse(u)?, parse(v)?, span)?;
            println!("{}", json!(hit));
            Ok(())
        }
        [cmd, src, opt @ ..] if cmd == "bounds" && opt.len() <= 1 => {
            let list = match opt.first() {
                Some(id) => model(src)?.isolate(id)?.compile()?,
                None => load(src)?,
            };
            let b = list.to_node().aabb();
            if b.is_empty() || !b.is_finite() {
                return Err("No finite bounds".into());
            }
            println!(
                "{}",
                json!({"min":b.min.to_array(),"max":b.max.to_array(),"size":b.size().to_array(),"center":b.center().to_array()})
            );
            Ok(())
        }
        [cmd, src, x, y, z] if cmd == "sample" => {
            let p = Vec3::new(parse(x)?, parse(y)?, parse(z)?);
            if !p.is_finite() {
                return Err("Expected finite coordinates".into());
            }
            let list = load(src)?;
            let mut field = f64::INFINITY;
            let mut edits = vec![];
            for edit in list.edits() {
                let operand = edit.node.eval(p);
                field = edit.op.fold(field, operand);
                edits.push(json!({"edit":edit.id,"operand":operand,"after":field}));
            }
            println!("{}", json!({"field":field,"edits":edits}));
            Ok(())
        }
        [cmd, src, dst, changes @ ..] if cmd == "patch" && !changes.is_empty() => {
            let mut patch = vec![];
            for assignment in changes {
                let (name, value) = assignment.split_once('=').ok_or("Expected PATH=VALUE")?;
                patch.push((name.to_owned(), parse(value)?));
            }
            save_model(dst, &model(src)?.patch(&patch)?)
        }
        [cmd, src, id, dst] if cmd == "isolate" => save_model(dst, &model(src)?.isolate(id)?),
        [cmd, src, view, mask, path, opt @ ..] if cmd == "overlay" && opt.len() <= 1 => {
            let span = opt.first().map_or(Ok(12.), |s| parse(s))?;
            let reference = read_target(view, mask.as_ref())?;
            let (iou, rgba) = reference.compare(&load(src)?, span, true)?;
            save_png(path, reference.size, &rgba)?;
            println!("{}", json!({"view":view,"iou":iou}));
            Ok(())
        }
        [cmd, src, config, dst] if cmd == "fit" => fit(src, config, dst),
        [] => {
            println!("{HELP}");
            Ok(())
        }
        _ => Err(HELP.into()),
    }
}
