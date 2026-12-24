//! Sparse deformation records shared by the clipmap bake and hit material tapes.
//!
//! A tape's register count occupies its record's low eight bits. The remaining
//! bits hold the four-word aligned address of a deformation record in `consts`
//! (zero denotes identity). Each record consists of a header, recent operations
//! in chronological order, a sparse hash table, and x-fastest brick samples.
//! All integer metadata is stored as exact numeric f32 values.

use sdf_core::{DEFORM_BRICK_SIZE, DeformField, Vec3, WarpKind};

pub(crate) const REGISTER_MASK: u32 = 255;
const MAX_RECORD_WORDS: usize = 1 << 26;
const MAX_PROBES: usize = 32;
const HEADER_WORDS: usize = 9;
const WARP_WORDS: usize = 12;
const BRICK_SIZE: usize = DEFORM_BRICK_SIZE;
const BRICK_WORDS: usize = BRICK_SIZE * BRICK_SIZE * BRICK_SIZE * 3;

pub(crate) fn field_address(registers: u32) -> usize {
    ((registers >> 8) * 4) as usize
}

fn hash(key: [i32; 3]) -> usize {
    let mut value = (key[0] as u32).wrapping_mul(0x9E3779B1)
        ^ (key[1] as u32).wrapping_mul(0x85EBCA77)
        ^ (key[2] as u32).wrapping_mul(0xC2B2AE3D);
    value ^= value >> 16;
    value = value.wrapping_mul(0x7FEB352D);
    (value ^ (value >> 15)) as usize
}

fn sparse_table(keys: &[[i32; 3]]) -> Result<Vec<[f32; 4]>, String> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    let mut capacity = (keys.len() * 2).next_power_of_two();
    // Bound the shader's probes even for an unlucky distribution of keys.
    loop {
        let mut table = vec![[0.0; 4]; capacity];
        let mut complete = true;
        for (index, key) in keys.iter().enumerate() {
            let start = hash(*key);
            let entry = (0..MAX_PROBES)
                .map(|probe| start.wrapping_add(probe) & (capacity - 1))
                .find(|&slot| table[slot][3] == 0.0);
            let Some(entry) = entry else {
                complete = false;
                break;
            };
            table[entry] = [
                key[0] as f32,
                key[1] as f32,
                key[2] as f32,
                (index + 1) as f32,
            ];
        }
        if complete {
            return Ok(table);
        }
        capacity *= 2;
        if capacity > (keys.len() * 64).next_power_of_two() {
            return Err("deformation brick hash table has excessive collisions".into());
        }
    }
}

/// Append a field after the tape constants and return the encoded address bits.
pub(crate) fn pack(field: &DeformField, consts: &mut Vec<f32>) -> Result<u32, String> {
    let bricks: Vec<_> = field.bricks().collect();
    let keys: Vec<_> = bricks.iter().map(|(key, _)| *key).collect();
    if keys
        .iter()
        .flatten()
        .any(|&component| component.abs_diff(0) >= (1 << 24))
    {
        return Err("deformation brick key exceeds exact GPU lattice range".into());
    }
    if bricks
        .iter()
        .any(|(_, samples)| samples.len() * 3 != BRICK_WORDS)
    {
        return Err("unexpected deformation brick size".into());
    }
    if bricks.len() > MAX_RECORD_WORDS / BRICK_WORDS {
        return Err("deformation fields exceed GPU address space".into());
    }
    let table = sparse_table(&keys)?;
    let address = consts.len().max(1).next_multiple_of(4);
    let words = HEADER_WORDS
        + field.recent().len() * WARP_WORDS
        + table.len() * 4
        + bricks.len() * BRICK_WORDS;
    if address + words > MAX_RECORD_WORDS {
        return Err("deformation fields exceed GPU address space".into());
    }
    consts.resize(address, 0.0);
    consts.reserve(words);
    let support = field.support();
    // Round the support out slightly for an f32 shader's boundary checks.
    let slack = if support.is_empty() {
        0.0
    } else {
        1e-6 * (1.0 + support.min.abs().max(support.max.abs()).max_element())
    };
    let support = support.expand(slack);
    consts.extend([field.recent().len() as f32, table.len() as f32]);
    consts.extend(support.min.as_vec3().to_array());
    consts.extend(support.max.as_vec3().to_array());
    consts.push(field.spacing() as f32);
    for warp in field.recent() {
        let center = warp.center();
        let (direction, strength, radius) = match warp.lobes().next().expect("identity lobe").kind()
        {
            WarpKind::Grab { delta } => (delta, 0.0, warp.radius()),
            WarpKind::Pinch { normal, strength } => (normal, strength, -warp.radius()),
        };
        consts.extend([
            center.x as f32,
            center.y as f32,
            center.z as f32,
            radius as f32,
            direction.x as f32,
            direction.y as f32,
            direction.z as f32,
            strength as f32,
            warp.symmetry().origin().x as f32,
            warp.symmetry().origin().y as f32,
            warp.symmetry().origin().z as f32,
            f32::from(warp.symmetry().axes()),
        ]);
    }
    consts.extend(table.into_iter().flatten());
    for (_, samples) in bricks {
        consts.extend(samples.iter().flatten().copied());
    }
    Ok(((address / 4) as u32) << 8)
}

/// Validate the worker's standalone field arena before a shader can follow
/// its offsets. The sparse table uses dense, one-based brick indices.
pub(crate) fn record_addresses(words: &[f32]) -> Option<Vec<u32>> {
    let mut fields = Vec::new();
    let mut end = 0usize;
    while end < words.len() {
        let start = end.max(1).next_multiple_of(4);
        let header = words.get(start..start + HEADER_WORDS)?;
        let recent = header[0] as usize;
        let capacity = header[1] as usize;
        if recent > 10
            || header[0] != recent as f32
            || capacity > words.len() / 4
            || header[1] != capacity as f32
            || (capacity != 0 && !capacity.is_power_of_two())
            || !header[8].is_finite()
            || header[8] <= 0.
        {
            return None;
        }
        let table = start + HEADER_WORDS + recent * WARP_WORDS;
        for warp in words
            .get(start + HEADER_WORDS..table)?
            .chunks_exact(WARP_WORDS)
        {
            if !warp[11].is_finite() || !(0.0..=7.0).contains(&warp[11]) || warp[3] == 0. {
                return None;
            }
        }
        let data = table + capacity * 4;
        let mut count = 0;
        let mut max_index = 0;
        for entry in words.get(table..data)?.chunks_exact(4) {
            let index = entry[3] as usize;
            if entry[3] != index as f32 {
                return None;
            }
            count += usize::from(index != 0);
            max_index = max_index.max(index);
        }
        if max_index != count || count > (words.len() - data) / BRICK_WORDS {
            return None;
        }
        end = data + count * BRICK_WORDS;
        fields.push((start / 4) as u32);
    }
    Some(fields)
}

/// CPU interpreter for verifying the packed data independently of field.map().
#[allow(dead_code)]
pub(crate) fn map(consts: &[f32], registers: u32, point: Vec3) -> Vec3 {
    let address = field_address(registers);
    if address == 0 {
        return point;
    }
    let vector = |offset: usize| {
        Vec3::new(
            consts[offset] as f64,
            consts[offset + 1] as f64,
            consts[offset + 2] as f64,
        )
        .as_vec3()
    };
    let mut point = point.as_vec3();
    if point.cmplt(vector(address + 2)).any() || point.cmpgt(vector(address + 5)).any() {
        return point.as_dvec3();
    }
    let recent = consts[address] as usize;
    for index in (0..recent).rev() {
        let base = address + HEADER_WORDS + index * WARP_WORDS;
        let radius = consts[base + 3];
        let direction = vector(base + 4);
        let strength = consts[base + 7];
        let origin = vector(base + 8);
        let axes = consts[base + 11] as u32;
        let mut displacement = Vec3::ZERO.as_vec3();
        for mask in 0..8 {
            if mask & !axes != 0 {
                continue;
            }
            let signs = Vec3::new(
                if mask & 1 == 0 { 1.0 } else { -1.0 },
                if mask & 2 == 0 { 1.0 } else { -1.0 },
                if mask & 4 == 0 { 1.0 } else { -1.0 },
            )
            .as_vec3();
            let mut center = vector(base);
            for axis in 0..3 {
                if mask & (1 << axis) != 0 {
                    center[axis] = origin[axis] - (center[axis] - origin[axis]);
                }
            }
            let local = point - center;
            let t2 = (local / radius.abs()).length_squared();
            if t2 < 1.0 {
                let weight = (1.0 - t2) * (1.0 - t2);
                let motion = direction * signs;
                if radius > 0.0 {
                    displacement -= motion * weight;
                } else {
                    displacement += (local - motion * local.dot(motion)) * (strength * weight);
                }
            }
        }
        point += displacement;
    }
    let capacity = consts[address + 1] as usize;
    let lattice = point / consts[address + 8];
    if capacity == 0 || lattice.abs().max_element() >= 268435456.0 {
        return point.as_dvec3();
    }
    let low = lattice.floor();
    let fraction = lattice - low;
    let low = low.as_ivec3();
    let table = address + HEADER_WORDS + recent * WARP_WORDS;
    let samples = table + capacity * 4;
    let mut displacement = Vec3::ZERO.as_vec3();
    for corner in 0..8 {
        let coordinate = [
            low.x + (corner & 1),
            low.y + ((corner >> 1) & 1),
            low.z + (corner >> 2),
        ];
        let key = coordinate.map(|axis| axis.div_euclid(BRICK_SIZE as i32));
        let start = hash(key);
        for probe in 0..MAX_PROBES {
            let entry = table + (start.wrapping_add(probe) & (capacity - 1)) * 4;
            let brick = consts[entry + 3] as usize;
            if brick == 0 {
                break;
            }
            if key
                == [
                    consts[entry] as i32,
                    consts[entry + 1] as i32,
                    consts[entry + 2] as i32,
                ]
            {
                let [x, y, z] = coordinate.map(|axis| axis.rem_euclid(BRICK_SIZE as i32) as usize);
                let sample = samples
                    + (brick - 1) * BRICK_WORDS
                    + 3 * (x + BRICK_SIZE * (y + BRICK_SIZE * z));
                let wx = if corner & 1 == 0 {
                    1.0 - fraction.x
                } else {
                    fraction.x
                };
                let wy = if corner & 2 == 0 {
                    1.0 - fraction.y
                } else {
                    fraction.y
                };
                let wz = if corner & 4 == 0 {
                    1.0 - fraction.z
                } else {
                    fraction.z
                };
                displacement += vector(sample) * (wx * wy * wz);
                break;
            }
        }
    }
    (point + displacement).as_dvec3()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdf_core::{Symmetry, Warp};

    #[test]
    fn packed_reflected_maps_match_the_cpu_field() {
        let origin = Vec3::new(0.13, -0.07, 0.21);
        for axes in 0..8 {
            let symmetry = Symmetry::new(axes, origin).unwrap();
            let warp = Warp::grab(Vec3::new(-0.2, 0.1, 0.3), 0.5, Vec3::new(0.1, 0.15, -0.08))
                .unwrap()
                .with_symmetry(symmetry)
                .unwrap();
            let field = DeformField::default().preview(warp);
            let mut consts = Vec::new();
            let registers = pack(&field, &mut consts).unwrap();
            for x in -5..=5 {
                for y in -5..=5 {
                    for z in -5..=5 {
                        let p = Vec3::new(x as f64, y as f64, z as f64) * 0.11;
                        assert!(map(&consts, registers, p).distance(field.map(p)) < 2e-6);
                    }
                }
            }
        }
    }
}
