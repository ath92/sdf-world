//! CPU picking against the ordered sculpt snapshot.

use super::{SceneRevision, split_map};
use crate::{
    DeformField, Edit, Interval, Ray, Vec3,
    bake::fold_interval,
    scene::{BASE_TRACE_STEPS, trace_field},
};
use std::sync::Arc;

/// Adjacent operands sculpted together share their inverse map. Keep their
/// original fold order, including cuts and blends across group boundaries.
struct Group<'a> {
    edits: &'a [Edit],
    field: Option<&'a DeformField>,
    source_lipschitz: f64,
}

impl SceneRevision {
    /// Pick the first surface of this immutable revision in world space.
    pub fn trace_sculpt(&self, ray: &Ray) -> Option<(f64, Vec3)> {
        let map_id = |edit: &Edit| split_map(&edit.node).1.map(Arc::as_ptr);
        let groups: Vec<_> = self
            .list
            .edits()
            .chunk_by(|a, b| map_id(a) == map_id(b))
            .map(|edits| Group {
                edits,
                field: split_map(&edits[0].node).1.map(Arc::as_ref),
                source_lipschitz: edits
                    .iter()
                    .map(|edit| split_map(&edit.node).0.lipschitz())
                    .fold(1.0, f64::max),
            })
            .collect();

        trace_field(
            ray,
            self.lipschitz,
            |p| {
                let mut value = f64::INFINITY;
                for group in &groups {
                    let source = group.field.map_or(p, |field| field.map(p));
                    for edit in group.edits {
                        let node = split_map(&edit.node).0;
                        let d = match node.translated_sphere() {
                            Some((center, radius)) => (source - center).length() - radius,
                            None => node.eval(source),
                        };
                        value = edit.op.fold(value, d);
                    }
                }
                value
            },
            |p, distance, domain, iteration| {
                // Every hard or smooth fold is non-expansive in the maximum
                // operand change. If no input can change by |f(p)|, the whole
                // fold keeps its sign. This usually avoids all subtree intervals.
                if groups.iter().all(|group| {
                    let (start, bounds) = match group.field {
                        Some(field) if field.support().intersects(domain) => {
                            (field.map(p), field.source_bounds(domain))
                        }
                        _ => (p, *domain),
                    };
                    let reach = (bounds.max - start).abs().max((bounds.min - start).abs());
                    reach.length() * group.source_lipschitz < distance
                }) {
                    return true;
                }
                // Shortening the step is normally cheaper than bounding
                // every subtree. If the ray is still marching after an
                // ordinary trace budget, switch to tighter CSG intervals
                // so a large global gradient cannot stall the pick.
                if iteration < BASE_TRACE_STEPS {
                    return false;
                }
                let mut range = Interval::point(f64::INFINITY);
                for group in &groups {
                    let bounds = group
                        .field
                        .map_or(*domain, |field| field.source_bounds(domain));
                    for edit in group.edits {
                        let child = split_map(&edit.node).0;
                        range = fold_interval(range, edit.op, child.interval(&bounds));
                    }
                }
                range.lo > 0.0 || range.hi < 0.0
            },
        )
    }
}
