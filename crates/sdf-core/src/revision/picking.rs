//! CPU picking against the ordered sculpt snapshot.

use super::{SceneRevision, split_map};
use crate::{
    Aabb, DeformField, Edit, Interval, Mat4, Node, Ray, Vec3,
    bake::fold_interval,
    scene::{BASE_TRACE_STEPS, trace_field},
};
use std::sync::Arc;

/// Adjacent operands sculpted together share their inverse map. Keep their
/// original fold order, including cuts and blends across group boundaries.
struct Group<'a> {
    edits: &'a [Edit],
    field: Option<&'a DeformField>,
    reach: Reach<'a>,
}

// Collapse all unwarped branches to one gradient bound. For each nested
// inverse map retain only the path to its coordinates, not its CSG siblings.
// A distant part then pays no step-size penalty for another part's Grabs.
#[derive(Default)]
struct Reach<'a> {
    plain: f64,
    maps: Vec<(Mat4, &'a DeformField, Reach<'a>)>,
}

impl<'a> Reach<'a> {
    fn include(&mut self, node: &'a Node, frame: Mat4, scale: f64) {
        match node {
            Node::Deform { field, child } => {
                let mut nested = Self::default();
                nested.include(child, Mat4::IDENTITY, 1.);
                self.maps.push((frame, field, nested));
            }
            Node::Transform { transform, child } if child.has_deformation() => {
                self.include(
                    child,
                    transform.to_mat4().inverse() * frame,
                    scale / transform.scale.abs().min_element(),
                );
            }
            Node::Union(children) | Node::Intersection(children) => {
                for child in children {
                    self.include(child, frame, scale);
                }
            }
            Node::Difference { a, b }
            | Node::SmoothUnion { a, b, .. }
            | Node::SmoothIntersection { a, b, .. }
            | Node::SmoothDifference { a, b, .. } => {
                self.include(a, frame, scale);
                self.include(b, frame, scale);
            }
            // Other coordinate operators retain their full conservative bound.
            _ => self.plain = self.plain.max(scale * node.lipschitz()),
        }
    }

    fn clear(&self, p: Vec3, bounds: &Aabb, distance: f64) -> bool {
        let reach = (bounds.max - p).abs().max((bounds.min - p).abs());
        if reach.length() * self.plain >= distance {
            return false;
        }
        self.maps.iter().all(|(frame, field, child)| {
            let (start, domain) = if *frame == Mat4::IDENTITY {
                (p, *bounds)
            } else {
                (frame.transform_point3(p), bounds.transform(frame))
            };
            child.clear(field.map(start), &field.source_bounds(&domain), distance)
        })
    }
}

impl SceneRevision {
    /// Pick the first surface of this immutable revision in world space.
    pub fn trace_sculpt(&self, ray: &Ray) -> Option<(f64, Vec3)> {
        let map_id = |edit: &Edit| split_map(&edit.node).1.map(Arc::as_ptr);
        let groups: Vec<_> = self
            .list
            .edits()
            .chunk_by(|a, b| map_id(a) == map_id(b))
            .map(|edits| {
                let mut reach = Reach::default();
                if self.lipschitz > 2. {
                    for edit in edits {
                        let child = split_map(&edit.node).0;
                        if child.has_deformation() {
                            reach.include(child, Mat4::IDENTITY, 1.);
                        } else {
                            reach.plain = reach.plain.max(child.lipschitz());
                        }
                    }
                }
                Group {
                    edits,
                    field: split_map(&edits[0].node).1.map(Arc::as_ref),
                    reach,
                }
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
                    group.reach.clear(start, &bounds, distance)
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
