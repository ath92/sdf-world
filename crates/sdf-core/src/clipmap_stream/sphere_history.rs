//! Incremental brick classification for an ordered history of sphere dabs.
//!
//! The tight box decides occupancy and supplies the sphere-only field bounds.
//! The larger pruning box decides which operands the bake needs. An appended
//! edit cannot change either prefix, even if the brick used to be empty.

use super::*;
use crate::bake::{fold_interval, pad_field_bounds};
use crate::classify::touches_zero;

const MIN_EDITS: usize = 32;
// Bound both metadata and variable-length active lists per worker.
const MAX_CELLS: usize = 8192;
const MAX_IDS: usize = 256 * 1024;
type Key = [u64; 4];

struct Prefix {
    len: usize,
    tight: Interval,
    expanded: Interval,
    active: Box<[u32]>,
}

#[derive(Default)]
pub(super) struct SphereHistory {
    edits: Vec<(EditOp, Vec3, f64)>,
    cells: HashMap<Key, Prefix>,
    order: VecDeque<Key>,
    ids: usize,
}

impl SphereHistory {
    /// Workers can skip revisions or receive a different branch after undo.
    /// Compare the actual operands in order, never just a revision or length.
    /// Materials don't affect the field or which IDs are active.
    pub(super) fn bind(&mut self, list: &EditList) -> bool {
        if list.len() < MIN_EDITS || list.has_deformation() {
            *self = Self::default();
            return false;
        }
        let mut edits = Vec::with_capacity(list.len());
        for edit in list.edits() {
            let Some((centre, radius)) = edit.node.translated_sphere() else {
                *self = Self::default();
                return false;
            };
            edits.push((edit.op, centre, radius));
        }
        if !edits.starts_with(&self.edits) {
            self.cells.clear();
            self.order.clear();
            self.ids = 0;
        }
        self.edits = edits;
        true
    }

    pub(super) fn plan(
        &mut self,
        list: &EditList,
        cell: PrimaryCell,
        timings: &mut WorkerTimings,
    ) -> Option<PreparedBrick> {
        if cell.known == KnownOccupancy::Empty {
            return None;
        }
        let domain = &cell.domain;
        let bounds = domain.brick_aabb(cell.cell);
        let origin = bounds.min;
        // Exact world coordinates avoid conflating shifted windows or LODs.
        let key = [origin.x, origin.y, origin.z, domain.brick_size()].map(f64::to_bits);
        timings.history_cells += 1;
        let identity = Interval::point(f64::INFINITY);
        let (start, mut tight, expanded, mut active) = match self.cells.get(&key) {
            Some(prefix) => {
                timings.history_hits += 1;
                (
                    prefix.len,
                    prefix.tight,
                    prefix.expanded,
                    prefix.active.to_vec(),
                )
            }
            None => (0, identity, identity, Vec::new()),
        };
        let old_ids = active.len();
        let expanded = extend_dominance(
            list,
            &prune_domain(domain, cell.cell),
            start,
            expanded,
            &mut active,
        );
        // An operand proven inert on the expanded domain is inert on the
        // tight box too. Only evaluate newly surviving IDs a second time.
        for &id in &active[old_ids..] {
            let edit = &list.edits()[id as usize];
            tight = fold_interval(tight, edit.op, edit.node.interval(&bounds));
        }
        if active.len() <= MAX_IDS {
            if start == 0 {
                self.order.push_back(key);
            }
            self.ids += active.len() - old_ids;
            self.cells.insert(
                key,
                Prefix {
                    len: list.len(),
                    tight,
                    expanded,
                    active: active.as_slice().into(),
                },
            );
            while self.cells.len() > MAX_CELLS || self.ids > MAX_IDS {
                let oldest = self.order.pop_front().unwrap();
                self.ids -= self.cells.remove(&oldest).unwrap().active.len();
            }
        }
        touches_zero(tight, domain.h()).then(|| PreparedBrick {
            level: cell.level,
            cell: cell.cell,
            active,
            bounds: pad_field_bounds(tight.lo, tight.hi),
            alias_of: None,
        })
    }
}
