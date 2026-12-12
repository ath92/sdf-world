use super::{ZERO, grid_interval, interpolate, pack_samples, sample_grid};
use crate::{Aabb, Interval, SceneError, Vec3};

const TILE_CELLS: usize = 4;
const TILE_SIDE: usize = TILE_CELLS + 1;
const PAGE_LEN: usize = TILE_SIDE.pow(3);
const PAGE_WORDS: usize = PAGE_LEN.div_ceil(3);
const FIRST_OFFSET: usize = 3;

/// A centred 4 m cube at up to six nested resolutions. A directory per level
/// maps 4³ cells to either a signed constant or a 5³ page with shared faces.
#[derive(Debug, PartialEq)]
pub struct SparseField {
    levels: Vec<Level>,
    pub(super) fingerprint: u64,
}

#[derive(Debug, PartialEq)]
struct Level {
    side: usize,
    directory: &'static [u8],
    pages: &'static [u8],
}

impl SparseField {
    /// Decode the SDFB layout produced by scripts/pack_mesh_lods.py.
    pub fn from_bytes(bytes: &'static [u8]) -> Result<Self, SceneError> {
        let invalid = || SceneError::SampledField("invalid sparse brick file");
        let Some((header, mut records)) = bytes.split_at_checked(8) else {
            return Err(invalid());
        };
        let count = usize::from(header[4]);
        if &header[..4] != b"SDFB" || header[5..] != [0; 3] || !(1..=6).contains(&count) {
            return Err(invalid());
        }
        let mut levels: Vec<Level> = Vec::with_capacity(count);
        for _ in 0..count {
            let (header, rest) = records.split_at_checked(4).ok_or_else(invalid)?;
            let side = word(&header[..2]);
            let pages = word(&header[2..]);
            if !(5..=129).contains(&side)
                || (side - 1) % TILE_CELLS != 0
                || levels.last().is_some_and(|fine| fine.side != 2 * side - 1)
            {
                return Err(invalid());
            }
            let tiles = ((side - 1) / TILE_CELLS).pow(3);
            let (directory, rest) = rest.split_at_checked(tiles * 2).ok_or_else(invalid)?;
            let (pages, rest) = rest
                .split_at_checked(pages * PAGE_LEN)
                .ok_or_else(invalid)?;
            let level = Level {
                side,
                directory,
                pages,
            };
            level.validate()?;
            levels.push(level);
            records = rest;
        }
        if !records.is_empty() {
            return Err(invalid());
        }
        Ok(Self {
            levels,
            fingerprint: bytes.iter().fold(0xcbf29ce484222325, |hash, &value| {
                (hash ^ u64::from(value)).wrapping_mul(0x100000001b3)
            }),
        })
    }

    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    pub(super) fn side(&self, level: usize) -> usize {
        self.levels[level].side
    }

    pub(super) fn eval(&self, p: Vec3, range: std::ops::Range<usize>, spacing: f64) -> f64 {
        let levels = &self.levels[range];
        let index = levels.partition_point(|level| level.cell() <= spacing);
        levels[index.saturating_sub(1)].eval(p)
    }

    pub(super) fn interval(&self, domain: &Aabb, range: std::ops::Range<usize>) -> Interval {
        // The same active list and edit-reuse proofs can serve several world
        // levels. Enclose every asset level the clipmap may choose.
        let (first, rest) = self.levels[range]
            .split_first()
            .expect("nonempty level range");
        let mut interval = grid_interval(domain, |p| first.eval(p));
        for level in rest {
            let bound = grid_interval(domain, |p| level.eval(p));
            interval = Interval::new(interval.lo.min(bound.lo), interval.hi.max(bound.hi));
        }
        interval
    }

    pub(super) fn constants(&self, range: std::ops::Range<usize>) -> Vec<f64> {
        let levels = &self.levels[range];
        // Tape layout: zero tag, level count, word count, relative offsets.
        // Each level then stores its side, spacing, directory and packed pages.
        let mut constants = vec![0.0; FIRST_OFFSET + levels.len()];
        constants[1] = levels.len() as f64;
        for (index, level) in levels.iter().enumerate() {
            constants[FIRST_OFFSET + index] = constants.len() as f64;
            constants.extend([level.side as f64, level.cell()]);
            constants.extend(level.directory.chunks_exact(2).map(|id| word(id) as f64));
            for page in level.pages.chunks_exact(PAGE_LEN) {
                constants.extend(pack_samples(page));
            }
        }
        constants[2] = constants.len() as f64;
        constants
    }
}

impl Level {
    fn cell(&self) -> f64 {
        4.0 / (self.side - 1) as f64
    }

    fn tiles(&self) -> usize {
        (self.side - 1) / TILE_CELLS
    }

    fn entry(&self, index: usize) -> usize {
        word(&self.directory[index * 2..index * 2 + 2])
    }

    fn eval(&self, p: Vec3) -> f64 {
        sample_level(self.side, self.cell(), p, |tile, index| {
            let id = self.entry(tile);
            match id {
                0 => 2 * ZERO,
                1 => 0,
                _ => self.pages[(id - 2) * PAGE_LEN + index],
            }
        })
    }

    fn validate(&self) -> Result<(), SceneError> {
        let page_count = self.pages.len() / PAGE_LEN;
        if self
            .directory
            .chunks_exact(2)
            .any(|entry| word(entry) >= 2 + page_count)
        {
            return Err(SceneError::SampledField(
                "sparse brick directory entry out of range",
            ));
        }
        for page in self.pages.chunks_exact(PAGE_LEN) {
            for (i, &sample) in page.iter().enumerate() {
                let x = i % TILE_SIDE;
                let y = i / TILE_SIDE % TILE_SIDE;
                let z = i / TILE_SIDE.pow(2);
                if sample == u8::MAX
                    || (x < TILE_CELLS && sample.abs_diff(page[i + 1]) > 33)
                    || (y < TILE_CELLS && sample.abs_diff(page[i + TILE_SIDE]) > 33)
                    || (z < TILE_CELLS && sample.abs_diff(page[i + TILE_SIDE.pow(2)]) > 33)
                {
                    return Err(SceneError::SampledField(
                        "invalid sparse brick distance step",
                    ));
                }
            }
        }
        let tiles = self.tiles();
        let tile_stride = [1, tiles, tiles * tiles];
        let page_stride = [1, TILE_SIDE, TILE_SIDE * TILE_SIDE];
        for index in 0..tiles.pow(3) {
            let entry = self.entry(index);
            for axis in 0..3 {
                let coordinate = index / tile_stride[axis] % tiles;
                let next = if coordinate + 1 == tiles {
                    0
                } else {
                    self.entry(index + tile_stride[axis])
                };
                if !self.shared_face(entry, next, page_stride[axis])
                    || (coordinate == 0 && !self.shared_face(0, entry, page_stride[axis]))
                {
                    return Err(SceneError::SampledField(
                        "sparse brick faces disagree or lack exterior padding",
                    ));
                }
            }
        }
        Ok(())
    }

    fn shared_face(&self, low: usize, high: usize, stride: usize) -> bool {
        if low < 2 && high < 2 {
            return low == high;
        }
        let sample = |entry, index| match entry {
            0 => 2 * ZERO,
            1 => 0,
            _ => self.pages[(entry - 2) * PAGE_LEN + index],
        };
        (0..PAGE_LEN)
            .filter(|i| i / stride % TILE_SIDE == 0)
            .all(|i| sample(low, i + TILE_CELLS * stride) == sample(high, i))
    }
}

fn word(bytes: &[u8]) -> usize {
    usize::from(u16::from_le_bytes([bytes[0], bytes[1]]))
}

pub(super) fn sample_packed(p: Vec3, offset: usize, read: &impl Fn(usize) -> f64) -> f64 {
    let side = read(offset) as usize;
    let cell = read(offset + 1);
    let directory = offset + 2;
    let pages = directory + ((side - 1) / TILE_CELLS).pow(3);
    sample_level(side, cell, p, |tile, index| {
        let id = read(directory + tile) as usize;
        match id {
            0 => 2 * ZERO,
            1 => 0,
            _ => super::unpack_sample(pages + (id - 2) * PAGE_WORDS, index, read),
        }
    })
}

pub(super) fn packed_offsets(read: &impl Fn(usize) -> f64) -> impl Iterator<Item = usize> + '_ {
    (FIRST_OFFSET..FIRST_OFFSET + read(1) as usize).map(|index| read(index) as usize)
}

fn sample_level(side: usize, cell: f64, p: Vec3, read: impl Fn(usize, usize) -> u8) -> f64 {
    let tiles = (side - 1) / TILE_CELLS;
    sample_grid(side, cell, p, |base, f| {
        let [x, y, z] = base.map(|axis| axis / TILE_CELLS);
        let tile = x + tiles * (y + tiles * z);
        let [x, y, z] = base.map(|axis| axis % TILE_CELLS);
        let first = x + TILE_SIDE * (y + TILE_SIDE * z);
        interpolate(first, TILE_SIDE, f, |index| read(tile, index))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Node, Primitive, sampled_field::SampledField};

    #[test]
    fn a_negative_constant_tile_can_contain_a_new_cavity() {
        // An analytic box supplies samples with known deep interior values.
        let side = 33u16;
        let tiles = 8;
        let mut directory = Vec::new();
        let mut pages = Vec::new();
        for z in 0..tiles {
            for y in 0..tiles {
                for x in 0..tiles {
                    let mut page = Vec::new();
                    for k in 0..TILE_SIDE {
                        for j in 0..TILE_SIDE {
                            for i in 0..TILE_SIDE {
                                let point = Vec3::new(
                                    (x * TILE_CELLS + i) as f64,
                                    (y * TILE_CELLS + j) as f64,
                                    (z * TILE_CELLS + k) as f64,
                                ) / 8.0
                                    - Vec3::splat(2.0);
                                let d = Node::cuboid(Vec3::splat(1.25)).eval(point);
                                page.push((127.0 + (256.0 * d).round().clamp(-127.0, 127.0)) as u8);
                            }
                        }
                    }
                    let id = if page.iter().all(|&b| b == 254) {
                        0
                    } else if page.iter().all(|&b| b == 0) {
                        1
                    } else {
                        let id = 2 + pages.len() / PAGE_LEN;
                        pages.extend(page);
                        id as u16
                    };
                    directory.extend(id.to_le_bytes());
                }
            }
        }
        let mut file = b"SDFB\x01\0\0\0".to_vec();
        file.extend(side.to_le_bytes());
        file.extend(((pages.len() / PAGE_LEN) as u16).to_le_bytes());
        file.extend(directory);
        file.extend(pages);
        let asset = SparseField::from_bytes(file.leak()).unwrap();
        let entry = asset.levels[0].entry(4 * (1 + tiles + tiles * tiles));
        assert_eq!(entry, 1, "center should use a signed constant tile");
        let field = SampledField::from_sparse(Box::leak(Box::new(asset)), 0..1).unwrap();
        let solid = Node::Primitive(Primitive::SampledField(field));
        assert!(solid.eval(Vec3::ZERO) < -0.4);
        let hollow = Node::difference(solid, Node::sphere(0.2));
        let tape = crate::compile(&hollow).unwrap();
        assert!(tape.eval(Vec3::ZERO) > 0.0);
        assert!(tape.eval(Vec3::X * 0.4) < 0.0);
        assert!(tape.eval(Vec3::X * 1.4) > 0.0);
    }
}
