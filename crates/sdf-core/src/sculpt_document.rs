//! Portable preset and parametric sculpt payloads. All words are little endian.
//! The four starting models are versioned assets: retain these builders when
//! introducing new versions. A parametric project instead embeds its complete
//! source model before the same brush suffix and field bindings. No transient
//! handles, acceleration structures or GPU state.
use crate::{
    DeformField, EditList, EditOp, Material, Node, Primitive, Symmetry, Transform, Vec3,
    examples::{SCULPT_RADIUS, sculpt_example},
    model::{MAX_JSON_BYTES, Model},
};
use std::sync::Arc;

const MAGIC: u32 = u32::from_le_bytes(*b"SDF1");
const PARAMETRIC: u32 = u32::from_le_bytes(*b"SDF2");
const BASES: [&str; 4] = [
    "sculpt",
    "sculpt_portrait",
    "sculpt_rover",
    "sculpt_snow_cone",
];
const MAX_DABS: usize = 4096;
const MAX_WORDS: usize = 64 * 1024 * 1024;

pub struct SculptDocument {
    pub scene: &'static str,
    pub list: EditList,
    pub model: Option<Model>,
}

/// Rebuild a parametric base while retaining the sculpted layers in world
/// coordinates. All parts of a base predate the first Grab, so they have
/// one shared deformation even when the new topology has more parts.
pub fn rebase(old: &Model, list: &EditList, new: &Model) -> Result<EditList, String> {
    let prefix = old.part_ids().count();
    if prefix == 0 || prefix > list.len() {
        return Err("Missing model base".into());
    }
    let mut next = new.compile()?;
    next.set_materials(list.materials().to_vec());
    if let Node::Deform { field, .. } = &list.edits()[0].node {
        for index in 0..next.len() {
            let child = Box::new(next.edits()[index].node.clone());
            next.replace_node(
                index,
                Node::Deform {
                    field: field.clone(),
                    child,
                },
            );
        }
    }
    for edit in &list.edits()[prefix..] {
        next.push_with_material(edit.op, edit.node.clone(), edit.material);
    }
    Ok(next)
}

fn base(scene: &str) -> Result<EditList, String> {
    if scene == "sculpt" {
        Ok(EditList::new(Node::sphere(SCULPT_RADIUS)))
    } else {
        Ok((sculpt_example(scene)
            .ok_or("Unknown starting model")?
            .build)())
    }
}

fn number(out: &mut Vec<u32>, value: f64) {
    let bits = value.to_bits();
    out.extend([bits as u32, (bits >> 32) as u32]);
}

fn block(out: &mut Vec<u32>, data: &[u32]) -> Result<(), String> {
    if out.len() + 1 + data.len() > MAX_WORDS {
        return Err("Sculpture exceeds the 256 MiB document limit".into());
    }
    out.push(data.len() as u32);
    out.extend_from_slice(data);
    Ok(())
}

pub fn encode(scene: &str, list: &EditList) -> Result<Vec<u32>, String> {
    encode_project(scene, list, None)
}

pub fn encode_project(
    scene: &str,
    list: &EditList,
    model: Option<&Model>,
) -> Result<Vec<u32>, String> {
    let index = BASES
        .iter()
        .position(|&s| s == scene)
        .ok_or("Unknown starting model")?;
    let mut out = Vec::new();
    let generated = if let Some(model) = model {
        let json = model.to_json();
        if scene != "sculpt" || json.len() > MAX_JSON_BYTES {
            return Err("Invalid parametric project".into());
        }
        out.extend([PARAMETRIC, json.len() as u32]);
        for chunk in json.as_bytes().chunks(4) {
            let mut word = [0; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            out.push(u32::from_le_bytes(word));
        }
        model.part_ids().count()
    } else {
        out.push(MAGIC);
        base(scene)?.len()
    };
    if list.len() < generated || list.len() - generated > MAX_DABS {
        return Err("Unsupported number of sculpt edits".into());
    }
    out.extend([
        index as u32,
        generated as u32,
        list.len() as u32,
        list.materials().len() as u32,
    ]);
    for m in list.materials() {
        let [r, g, b] = m.albedo;
        out.extend([
            u32::from_le_bytes([r, g, b, 0]),
            m.metalness.to_bits(),
            m.roughness.to_bits(),
            m.opacity.to_bits(),
        ]);
    }
    // A Grab shares the same map across contiguous operands. Emit each
    // group once, retaining the exact lattice and its recent analytic maps.
    let mut previous = None;
    for (i, edit) in list.edits().iter().enumerate() {
        let (node, field) = match &edit.node {
            Node::Deform { child, field } => (child.as_ref(), Some(field)),
            node => (node, None),
        };
        match field {
            None => out.push(0),
            Some(f) if previous.is_some_and(|p| Arc::ptr_eq(p, f)) => out.push(1),
            Some(f) => {
                out.push(2);
                block(&mut out, &f.encode_lattice_words())?;
                block(&mut out, &f.encode_recent_words())?;
            }
        }
        previous = field;
        if i < generated {
            continue;
        }
        let (sym, node) = match node {
            Node::Mirror { symmetry, child } => (*symmetry, child.as_ref()),
            _ => (Symmetry::default(), node),
        };
        let Node::Transform { transform, child } = node else {
            return Err("Expected a brush translation".into());
        };
        let Node::Primitive(Primitive::Sphere { radius }) = child.as_ref() else {
            return Err("Expected a sphere dab".into());
        };
        if *transform != Transform::from_translation(transform.translation) {
            return Err("Unsupported brush transform".into());
        }
        out.extend([
            edit.op.kind().into(),
            edit.material.map_or(u32::MAX, u32::from),
            sym.axes().into(),
        ]);
        for v in [edit.op.blend(), *radius]
            .into_iter()
            .chain(transform.translation.to_array())
            .chain(sym.origin().to_array())
        {
            number(&mut out, v);
        }
    }
    if out.len() > MAX_WORDS {
        return Err("Sculpture is too large".into());
    }
    Ok(out)
}

struct Reader<'a>(&'a [u32]);
impl<'a> Reader<'a> {
    fn word(&mut self) -> Result<u32, String> {
        let (first, rest) = self.0.split_first().ok_or("Truncated sculpt document")?;
        self.0 = rest;
        Ok(*first)
    }
    fn number(&mut self) -> Result<f64, String> {
        let x = f64::from_bits(u64::from(self.word()?) | (u64::from(self.word()?) << 32));
        if !x.is_finite() || x.abs() > 100_000.0 {
            return Err("Invalid brush coordinate".into());
        }
        Ok(x)
    }
    fn point(&mut self) -> Result<Vec3, String> {
        Ok(Vec3::new(self.number()?, self.number()?, self.number()?))
    }
    fn block(&mut self) -> Result<&'a [u32], String> {
        let len = self.word()? as usize;
        let (data, rest) = self
            .0
            .split_at_checked(len)
            .ok_or("Truncated deformation")?;
        self.0 = rest;
        Ok(data)
    }
}

pub fn decode(words: &[u32]) -> Result<SculptDocument, String> {
    let mut r = Reader(words);
    if words.len() > MAX_WORDS {
        return Err("Unsupported sculpt document".into());
    }
    let model = match r.word()? {
        MAGIC => None,
        PARAMETRIC => {
            let len = r.word()? as usize;
            if len > MAX_JSON_BYTES {
                return Err("Model source too large".into());
            }
            let (source, rest) =
                r.0.split_at_checked(len.div_ceil(4))
                    .ok_or("Truncated model source")?;
            r.0 = rest;
            let bytes: Vec<_> = source
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .take(len)
                .collect();
            Some(Model::from_json(
                std::str::from_utf8(&bytes).map_err(|_| "Invalid UTF-8 model source")?,
            )?)
        }
        _ => return Err("Unsupported sculpt document".into()),
    };
    let scene = *BASES
        .get(r.word()? as usize)
        .ok_or("Unknown starting model")?;
    let mut list = match &model {
        Some(m) if scene == "sculpt" => m.compile()?,
        Some(_) => return Err("Invalid parametric scene".into()),
        None => base(scene)?,
    };
    let stored_base = r.word()? as usize;
    let count = r.word()? as usize;
    let generated = list.len();
    // The first release grouped same-material parts into a single operand.
    // The whole starting model predates every brush stroke, so its parts
    // share one deformation. Only the authored suffix has independent maps.
    let grouped = matches!(
        (scene, stored_base),
        ("sculpt_portrait", 12) | ("sculpt_rover", 34) | ("sculpt_snow_cone", 52)
    );
    if (!grouped && stored_base != generated)
        || !(stored_base..=stored_base + MAX_DABS).contains(&count)
    {
        return Err("Invalid sculpt edit count".into());
    }
    let palette_len = r.word()? as usize;
    if palette_len > crate::MAX_MATERIALS {
        return Err("Invalid palette size".into());
    }
    let mut palette = Vec::with_capacity(palette_len);
    for _ in 0..palette_len {
        let [red, green, blue, _] = r.word()?.to_le_bytes();
        let m = Material {
            albedo: [red, green, blue],
            metalness: f32::from_bits(r.word()?),
            roughness: f32::from_bits(r.word()?),
            opacity: f32::from_bits(r.word()?),
        };
        m.validate().map_err(|e| e.to_string())?;
        palette.push(m);
    }
    list.set_materials(palette);
    let mut previous: Option<Arc<DeformField>> = None;
    for i in 0..generated + (count - stored_base) {
        let tag = if grouped && (1..generated).contains(&i) {
            u32::from(previous.is_some())
        } else {
            r.word()?
        };
        if model.is_some() && (1..generated).contains(&i) && tag != u32::from(previous.is_some()) {
            return Err("Inconsistent model deformation".into());
        }
        let field = match tag {
            0 => None,
            1 => Some(previous.clone().ok_or("Missing deformation group")?),
            2 => Some(Arc::new(DeformField::from_document_words(
                r.block()?,
                r.block()?,
            )?)),
            _ => return Err("Unknown deformation group".into()),
        };
        if grouped && i == 0 {
            for _ in 1..stored_base {
                if r.word()? != u32::from(field.is_some()) {
                    return Err("Inconsistent starting model deformation".into());
                }
            }
        }
        if i >= generated {
            let kind = r.word()?;
            let material = match r.word()? {
                u32::MAX => None,
                id if (id as usize) < palette_len => Some(id as u16),
                _ => return Err("Unknown brush material".into()),
            };
            let axes = u8::try_from(r.word()?).map_err(|_| "Invalid symmetry")?;
            let k = r.number()?;
            let radius = r.number()?;
            let center = r.point()?;
            let sym = Symmetry::new(axes, r.point()?).ok_or("Invalid symmetry")?;
            if !(0.001..=8.0).contains(&radius) || !(0.0..=8.0).contains(&k) {
                return Err("Invalid brush radius".into());
            }
            let op = match kind {
                0 if k == 0.0 => EditOp::Union,
                1 if k == 0.0 => EditOp::Subtract,
                3 if k > 0.0 => EditOp::SmoothUnion { k },
                4 if k > 0.0 => EditOp::SmoothSubtract { k },
                _ => return Err("Invalid sculpt operation".into()),
            };
            list.push_with_material(
                op,
                Node::mirror(sym, Node::translate(center, Node::sphere(radius))),
                material,
            );
        }
        if let Some(f) = &field {
            let child = Box::new(list.edits()[i].node.clone());
            list.replace_node(
                i,
                Node::Deform {
                    field: f.clone(),
                    child,
                },
            );
        }
        previous = field;
    }
    if !r.0.is_empty() {
        return Err("Unexpected data after sculpt".into());
    }
    list.validate_materials().map_err(|e| e.to_string())?;
    Ok(SculptDocument { scene, list, model })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EditSession, Warp};

    #[test]
    fn parametric_base_survives_grab_dabs_and_topology_changes() {
        let part = r#"{"shape":"sphere","id":"head","radius":2}"#;
        let model = Model::from_json(&format!(r#"{{"version":1,"parts":[{part}]}}"#)).unwrap();
        let mut session = EditSession::from_edit_list(model.compile().unwrap());
        let warp = Warp::grab(Vec3::Z, 0.1, Vec3::X * 0.02).unwrap();
        session.set_deformation(session.deformation().appended(warp));
        session.add(
            EditOp::Subtract,
            Node::translate(Vec3::Y, Node::sphere(0.3)),
        );
        let next = Model::from_json(&format!(r#"{{"version":1,"parts":[{part},{{"shape":"sphere","id":"ear","radius":1,"center":[2,0,0]}}]}}"#)).unwrap();
        let list = rebase(&model, &session.composed_list(), &next).unwrap();
        assert_eq!(list.len(), 3);
        assert!(matches!(list.edits()[1].node, Node::Deform { .. }));
        let words = encode_project("sculpt", &list, Some(&next)).unwrap();
        for n in 0..words.len() {
            assert!(decode(&words[..n]).is_err());
        }
        let round_trip = decode(&words).unwrap();
        assert_eq!(round_trip.model.unwrap().to_json(), next.to_json());
        assert_eq!(round_trip.list.to_node(), list.to_node());
    }

    #[test]
    fn round_trip_across_grab_groups() {
        for scene in BASES {
            let mut session = EditSession::from_edit_list(base(scene).unwrap());
            let sym = Symmetry::new(3, Vec3::new(0.1, 0.0, 0.0)).unwrap();
            let id = session
                .add_material(Material::new([184, 97, 62], 0.7, 0.23))
                .unwrap();
            session.add_with_material(
                EditOp::SmoothUnion { k: 0.1 },
                Node::mirrored_sphere(sym, Vec3::Z, 0.2),
                Some(id),
            );
            let warp = Warp::grab(Vec3::Z, 0.1, Vec3::X * 0.02)
                .unwrap()
                .with_symmetry(sym)
                .unwrap();
            for _ in 0..10 {
                assert!(session.set_deformation(session.deformation().appended(warp)));
            }
            session.add(
                EditOp::Subtract,
                Node::mirrored_sphere(Symmetry::default(), Vec3::Y, 0.1),
            );
            assert!(session.set_deformation(session.deformation().appended(warp)));
            let list = session.composed_list();
            let data = encode(scene, &list).unwrap();
            let restored = decode(&data).unwrap();
            assert_eq!(restored.scene, scene);
            assert_eq!(list.materials(), restored.list.materials());
            assert_eq!(list.to_node(), restored.list.to_node());
            assert_eq!(encode(scene, &restored.list).unwrap(), data);
        }
    }

    #[test]
    fn opens_grouped_examples_with_grab_and_a_later_dab() {
        for (scene, old_len) in [
            ("sculpt_portrait", 12),
            ("sculpt_rover", 34),
            ("sculpt_snow_cone", 52),
        ] {
            let mut session = EditSession::from_edit_list(base(scene).unwrap());
            let warp = Warp::grab(Vec3::Z, 0.1, Vec3::X * 0.02).unwrap();
            session.set_deformation(session.deformation().appended(warp));
            session.add(
                EditOp::Subtract,
                Node::mirrored_sphere(Symmetry::default(), Vec3::Y, 0.1),
            );
            let list = session.composed_list();
            let current = encode(scene, &list).unwrap();
            let mut old = current.clone();
            let first = 5 + 4 * list.materials().len();
            let lattice = first + 1;
            let recent = lattice + 1 + old[lattice] as usize;
            let repeats = recent + 1 + old[recent] as usize;
            old.drain(repeats + old_len - 1..repeats + current[2] as usize - 1);
            old[2] = old_len as u32;
            old[3] = old[2] + 1;
            assert_eq!(encode(scene, &decode(&old).unwrap().list).unwrap(), current);
            old[repeats] = 0;
            assert!(decode(&old).is_err());
        }
    }

    #[test]
    fn rejects_bad_data() {
        let words = encode("sculpt", &base("sculpt").unwrap()).unwrap();
        for n in 0..words.len() {
            assert!(decode(&words[..n]).is_err());
        }
        for index in 0..words.len() {
            let mut bad = words.clone();
            bad[index] = u32::MAX;
            assert!(decode(&bad).is_err());
        }
    }
}
