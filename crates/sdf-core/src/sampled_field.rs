//! A small prebaked cubic field with a signed, quantized narrow band.

use crate::{Aabb, Interval, SceneError, Vec3};

mod sparse;
pub use sparse::SparseField;

const ZERO: u8 = 127;
const TICKS_PER_CELL: f64 = 32.0;
pub const LIPSCHITZ: f64 = 2.0;
pub(crate) const HEADER: usize = 2;

/// A centred grid of signed distance samples, with x varying fastest.
/// The boundary is saturated positive so the exterior can extend continuously.
#[derive(Clone, Copy, PartialEq)]
pub struct SampledField {
    side: usize,
    cell: f64,
    samples: Samples,
    fingerprint: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Samples {
    Dense(&'static [u8]),
    Sparse {
        field: &'static SparseField,
        first: usize,
        end: usize,
    },
}

impl std::fmt::Debug for SampledField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SampledField")
            .field("side", &self.side)
            .field("cell", &self.cell)
            .field("fingerprint", &self.fingerprint)
            .finish()
    }
}

impl SampledField {
    /// Each sample encodes `(byte - 127) * cell / 32`. Adjacent values
    /// are checked so the trilinear interpolant has a Lipschitz bound of 2.
    /// A side length of 57 is the largest grid that fits in one tape block.
    pub fn from_baked(side: usize, cell: f32, samples: &'static [u8]) -> Result<Self, SceneError> {
        if !(2..=57).contains(&side)
            || !(cell / TICKS_PER_CELL as f32).is_normal()
            || cell <= 0.0
            || !(cell * side as f32).is_finite()
            || samples.len() != side * side * side
        {
            return Err(SceneError::SampledField(
                "invalid grid dimensions or cell size",
            ));
        }
        let last = side - 1;
        let mut fingerprint = 0xcbf29ce484222325u64;
        for (index, &sample) in samples.iter().enumerate() {
            let x = index % side;
            let y = index / side % side;
            let z = index / (side * side);
            if [x, y, z].iter().any(|&axis| axis == 0 || axis == last) && sample != 2 * ZERO {
                return Err(SceneError::SampledField(
                    "boundary samples must be saturated exterior",
                ));
            }
            if sample == u8::MAX
                || (x < last && sample.abs_diff(samples[index + 1]) > 33)
                || (y < last && sample.abs_diff(samples[index + side]) > 33)
                || (z < last && sample.abs_diff(samples[index + side * side]) > 33)
            {
                return Err(SceneError::SampledField(
                    "invalid sample or adjacent distance step",
                ));
            }
            fingerprint = (fingerprint ^ u64::from(sample)).wrapping_mul(0x100000001b3);
        }
        Ok(Self {
            side,
            cell: f64::from(cell),
            samples: Samples::Dense(samples),
            fingerprint,
        })
    }

    pub fn from_sparse(
        field: &'static SparseField,
        levels: std::ops::Range<usize>,
    ) -> Result<Self, SceneError> {
        if levels.is_empty() || levels.end > field.level_count() {
            return Err(SceneError::SampledField("sparse asset level out of range"));
        }
        let side = field.side(levels.start);
        Ok(Self {
            side,
            cell: 4.0 / (side - 1) as f64,
            samples: Samples::Sparse {
                field,
                first: levels.start,
                end: levels.end,
            },
            fingerprint: field.fingerprint,
        })
    }

    pub(crate) fn has_multiple_levels(self) -> bool {
        matches!(self.samples, Samples::Sparse { first, end, .. } if end > first + 1)
    }

    pub(crate) fn identity(self) -> [u64; 4] {
        let selected_levels = match self.samples {
            Samples::Dense(_) => 0,
            Samples::Sparse { first, end, .. } => (end - first) as u64,
        };
        [
            selected_levels,
            self.side as u64,
            self.cell.to_bits(),
            self.fingerprint,
        ]
    }

    pub fn aabb(self) -> Aabb {
        Aabb::from_center_half(Vec3::ZERO, Vec3::splat(half_extent(self.side, self.cell)))
    }

    pub fn eval(self, p: Vec3) -> f64 {
        self.eval_for_spacing(p, 0.0)
    }

    pub fn eval_for_spacing(self, p: Vec3, spacing: f64) -> f64 {
        match self.samples {
            Samples::Dense(samples) => {
                sample_dense(self.side, self.cell, p, |index| samples[index])
            }
            Samples::Sparse { field, first, end } => field.eval(p, first..end, spacing),
        }
    }

    pub(crate) fn interval(self, domain: &Aabb) -> Interval {
        match self.samples {
            Samples::Dense(_) => grid_interval(domain, |p| self.eval(p)),
            Samples::Sparse { field, first, end } => field.interval(domain, first..end),
        }
    }

    pub(crate) fn constants(self) -> Vec<f64> {
        match self.samples {
            Samples::Dense(samples) => {
                let mut constants = Vec::with_capacity(packed_len(self.side));
                constants.extend([self.side as f64, self.cell]);
                constants.extend(pack_samples(samples));
                constants
            }
            Samples::Sparse { field, first, end } => field.constants(first..end),
        }
    }
}

fn pack_samples(samples: &[u8]) -> impl Iterator<Item = f64> + '_ {
    // Three bytes per constant survive the tape's f64-to-f32 upload exactly.
    samples.chunks(3).map(|chunk| {
        let mut word = [0; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        f64::from(u32::from_le_bytes(word))
    })
}

fn packed_len(side: usize) -> usize {
    HEADER + (side * side * side).div_ceil(3)
}

pub(crate) fn packed_block_len(read: impl Fn(usize) -> f64) -> usize {
    let side = read(0) as usize;
    if side == 0 {
        read(2) as usize
    } else {
        packed_len(side)
    }
}

fn unpack_sample(base: usize, index: usize, read: &impl Fn(usize) -> f64) -> u8 {
    let word = read(base + index / 3) as u32;
    (word >> (8 * (index % 3))) as u8
}

// Shared by the f64 tape and the packed-GPU-layout reference.
#[doc(hidden)]
pub fn eval_packed(p: Vec3, read: impl Fn(usize) -> f64) -> f64 {
    eval_packed_for_spacing(p, 0.0, read)
}

#[doc(hidden)]
pub fn eval_packed_for_spacing(p: Vec3, spacing: f64, read: impl Fn(usize) -> f64) -> f64 {
    let side = read(0) as usize;
    if side != 0 {
        return sample_dense(side, read(1), p, |index| {
            unpack_sample(HEADER, index, &read)
        });
    }
    let offsets = sparse::packed_offsets(&read);
    let mut selected = read(3) as usize;
    for offset in offsets
        .skip(1)
        .take_while(|&offset| read(offset + 1) <= spacing)
    {
        selected = offset;
    }
    sparse::sample_packed(p, selected, &read)
}

pub(crate) fn packed_interval(domain: &Aabb, read: impl Fn(usize) -> f64) -> Interval {
    if read(0) != 0.0 {
        return grid_interval(domain, |p| eval_packed(p, &read));
    }
    let mut bounds = sparse::packed_offsets(&read)
        .map(|offset| grid_interval(domain, |p| sparse::sample_packed(p, offset, &read)));
    let first = bounds.next().expect("validated sparse field has levels");
    bounds.fold(first, |a, b| Interval::new(a.lo.min(b.lo), a.hi.max(b.hi)))
}

pub(crate) fn grid_interval(domain: &Aabb, eval: impl FnOnce(Vec3) -> f64) -> Interval {
    let center = domain.center();
    let value = eval(center);
    // Each trilinear partial is bounded by the largest edge slope, 33/32.
    // The full gradient is bounded by sqrt(3) * 33/32, below 2.
    let reach = (domain.max - center).max(center - domain.min).length() * LIPSCHITZ;
    let pad = (value.abs() + reach).max(1.0) * (8.0 * f64::EPSILON);
    Interval::new(value - reach - pad, value + reach + pad)
}

fn half_extent(side: usize, cell: f64) -> f64 {
    (side - 1) as f64 * cell * 0.5
}

fn sample_dense(side: usize, cell: f64, p: Vec3, read: impl Fn(usize) -> u8) -> f64 {
    sample_grid(side, cell, p, |[x, y, z], f| {
        interpolate(x + side * (y + side * z), side, f, read)
    })
}

fn sample_grid(side: usize, cell: f64, p: Vec3, read: impl FnOnce([usize; 3], Vec3) -> f64) -> f64 {
    let half = Vec3::splat(half_extent(side, cell));
    let clamped = p.clamp(-half, half);
    let outside = (p - clamped).length();
    let quantum = cell / TICKS_PER_CELL;
    if outside > 0.0 {
        return outside + f64::from(ZERO) * quantum;
    }
    let limit = Vec3::splat((side - 1) as f64);
    let local = ((p + half) / cell).clamp(Vec3::ZERO, limit);
    let base = local.floor().min(limit - Vec3::ONE);
    let f = local - base;
    read(base.to_array().map(|axis| axis as usize), f) * quantum
}

fn interpolate(first: usize, side: usize, f: Vec3, read: impl Fn(usize) -> u8) -> f64 {
    let slice = side * side;
    let sample = |index| f64::from(read(index)) - f64::from(ZERO);
    let lerp = |a: f64, b: f64, t| a + (b - a) * t;
    let row = |index| lerp(sample(index), sample(index + 1), f.x);
    let low = lerp(row(first), row(first + side), f.y);
    let high = lerp(row(first + slice), row(first + slice + side), f.y);
    lerp(low, high, f.z)
}
