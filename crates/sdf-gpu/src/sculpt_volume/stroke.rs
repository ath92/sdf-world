//! Immutable press field and an ordered analytic suffix. Each reflected
//! patch has its own base samples. All patches share one folded dab list.
use super::{Params, SIDE};
use bytemuck::{Pod, Zeroable};
use sdf_core::{Aabb, EditOp, Symmetry, Vec3};

// Uniform staging capacity, independent of the number of authored edits.
// A full segment is folded into a new source without publishing it.
pub(crate) const CAPACITY: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Header {
    low: [u32; 4],
    high: [u32; 4],
    old_low: [u32; 4],
    old_high: [u32; 4],
    plane: [f32; 4],
}

pub(crate) struct Stroke {
    pub symmetry: Symmetry,
    pub pending: Vec<std::sync::Weak<sdf_core::SceneRevision>>,
    // A rapid second gesture can publish before the first has refilled.
    pub earlier: Vec<Aabb>,
    bounds: Aabb,
    origin: Vec3,
    h: f64,
    header: Header,
    pub dirty: bool,
    pub(super) dabs: Vec<[f32; 8]>,
}

impl Stroke {
    pub fn new(symmetry: Symmetry) -> Self {
        Self {
            symmetry,
            pending: Vec::new(),
            earlier: Vec::new(),
            bounds: Aabb::empty(),
            origin: Vec3::ZERO,
            h: 0.,
            header: Header::zeroed(),
            dirty: false,
            dabs: Vec::new(),
        }
    }

    pub fn include_warp(&mut self, warp: sdf_core::Warp) {
        for lobe in warp.lobes() {
            self.earlier.push(lobe.support());
            let center = self.symmetry.fold_point(lobe.center());
            self.bounds = self
                .bounds
                .union(&Aabb::from_center_half(center, Vec3::splat(lobe.radius())));
        }
    }

    pub fn len(&self) -> usize {
        self.dabs.len()
    }

    pub fn push(&mut self, center: Vec3, radius: f64, op: EditOp) -> bool {
        if self.len() >= CAPACITY || !center.is_finite() || !(radius > 0. && radius.is_finite()) {
            return false;
        }
        let p = self.symmetry.fold_point(center);
        self.dabs.push([
            p.x as f32,
            p.y as f32,
            p.z as f32,
            if op.is_subtract() {
                -radius as f32
            } else {
                radius as f32
            },
            op.blend() as f32,
            0.,
            0.,
            0.,
        ]);
        let reach = radius + op.blend();
        self.bounds = self
            .bounds
            .union(&Aabb::from_center_half(p, Vec3::splat(reach)));
        // Sample only the touched box plus a trilinear and normal halo.
        // Keep the lattice fixed while extending a stroke. Recenter or
        // coarsen it only if the next patch no longer fits the tile.
        let end = SIDE as f64;
        self.dirty = true;
        if self.h == 0.
            || (self.bounds.min - self.origin).min_element() < 3. * self.h
            || (self.bounds.max - self.origin).max_element() > (end - 3.) * self.h
        {
            self.h = (radius / 10.).max(self.bounds.size().max_element() / (end - 8.) * 1.25);
            self.origin = self.bounds.center() - Vec3::splat(self.h * end * 0.5);
            self.header.old_low = [0; 4];
            self.header.old_high = [0; 4];
        }
        let lo = ((self.bounds.min - self.origin) / self.h - 3.)
            .floor()
            .max(Vec3::ZERO)
            .as_uvec3();
        let hi = ((self.bounds.max - self.origin) / self.h + 3.)
            .ceil()
            .min(Vec3::splat(end))
            .as_uvec3();
        self.header = Header {
            low: lo.extend(self.len() as u32).to_array(),
            high: hi.extend(self.symmetry.axes() as u32).to_array(),
            old_low: self.header.old_low,
            old_high: self.header.old_high,
            plane: self.symmetry.origin().as_vec3().extend(0.).to_array(),
        };
        true
    }

    // Multiple pointer samples can arrive between two GPU submissions.
    // Only skip texels that the GPU has actually been asked to populate.
    pub(super) fn submitted(&mut self) {
        self.header.old_low = self.header.low;
        self.header.old_high = self.header.high;
        self.dirty = false;
    }

    pub fn rebase(&mut self) {
        self.dabs.clear();
        self.header.old_low = [0; 4];
        self.header.old_high = [0; 4];
    }

    pub(super) fn needs_capture(&self) -> bool {
        self.header.low[..3] != self.header.old_low[..3]
            || self.header.high[..3] != self.header.old_high[..3]
    }

    pub(super) fn extent(&self) -> wgpu::Extent3d {
        let n = |i: usize| self.header.high[i] - self.header.low[i];
        wgpu::Extent3d {
            width: n(0),
            height: n(1),
            depth_or_array_layers: n(2) * self.symmetry.reflections().count() as u32,
        }
    }

    pub(super) fn params(&self, focus: Vec3, lipschitz: f64) -> Params {
        let mut params = Params::zeroed();
        params.flags = [0, 0, self.symmetry.reflections().count() as u32, 3];
        params.stroke = self.header;
        for (r, mask) in params.regions.iter_mut().zip(self.symmetry.reflections()) {
            r.grid = (self.symmetry.reflect_point(self.origin, mask) - focus)
                .as_vec3()
                .extend(self.h as f32)
                .to_array();
            r.warp = self
                .symmetry
                .reflect_vector(Vec3::ONE, mask)
                .as_vec3()
                .extend(0.)
                .to_array();
            r.scale = [self.h as f32, (0.55 / lipschitz.max(1.)) as f32, 0., 0.];
        }
        params
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_submitted_texels_survive_coalescing_and_reanchoring() {
        let mut stroke = Stroke::new(Symmetry::default());
        let push = |s: &mut Stroke, x| assert!(s.push(Vec3::X * x, 1., EditOp::Union));
        push(&mut stroke, 0.);
        push(&mut stroke, 0.25);
        assert!(stroke.needs_capture());
        assert_eq!(stroke.header.old_high, [0; 4]);
        stroke.submitted();
        let initial = stroke.header.high;
        push(&mut stroke, 0.25);
        assert!(stroke.dirty && !stroke.needs_capture());
        push(&mut stroke, 0.5);
        push(&mut stroke, 1.);
        assert!(stroke.needs_capture());
        assert_eq!(stroke.header.old_high, initial);
        push(&mut stroke, 12.);
        assert_eq!(stroke.header.old_high, [0; 4]);
        assert!(stroke.extent().width <= SIDE);
        assert!(stroke.origin.x + stroke.h * 2. < -1.);
        assert!(stroke.origin.x + stroke.h * f64::from(SIDE - 2) > 13.);
    }

    #[test]
    fn first_dab_keeps_an_unfinished_symmetric_grab_in_the_sampled_field() {
        let symmetry = Symmetry::new(1, Vec3::ZERO).unwrap();
        let warp = sdf_core::Warp::grab(Vec3::X * 2., 0.8, Vec3::Y * 0.3)
            .unwrap()
            .with_symmetry(symmetry)
            .unwrap();
        let mut stroke = Stroke::new(symmetry);
        stroke.include_warp(warp);
        assert!(stroke.push(Vec3::new(-2., 1., 0.), 0.15, EditOp::Union));
        assert_eq!(stroke.earlier, warp.support_regions().collect::<Vec<_>>());
        assert!(stroke.bounds.contains(Vec3::new(2., -0.8, 0.)));
        assert!(stroke.bounds.contains(Vec3::new(2., 1.15, 0.)));
        assert!(stroke.bounds.size().x < 2.);
        assert_eq!(stroke.len(), 1);
    }

    #[test]
    fn one_signed_dab_covers_all_reflections_and_rebase_retains_the_footprint() {
        let symmetry = Symmetry::new(5, Vec3::new(1., 0., 2.)).unwrap();
        let mut stroke = Stroke::new(symmetry);
        let point = Vec3::new(-1., 1., -2.);
        assert!(stroke.push(point, 1., EditOp::SmoothSubtract { k: 0.5 }));
        assert_eq!(stroke.dabs[0][..5], [3., 1., 6., -1., 0.5]);
        assert_eq!(stroke.params(Vec3::ZERO, 1.).flags, [0, 0, 4, 3]);
        assert_eq!(
            stroke.extent().depth_or_array_layers,
            stroke.extent().width * 4
        );
        for _ in 1..CAPACITY {
            assert!(stroke.push(point, 1., EditOp::Union));
        }
        assert!(!stroke.push(point, 1., EditOp::Union));
        stroke.submitted();
        stroke.rebase();
        assert!(stroke.push(point, 0.5, EditOp::Union));
        assert_eq!(stroke.len(), 1);
        assert!(stroke.needs_capture());
        assert_eq!(stroke.bounds.size(), Vec3::splat(3.));
    }
}
