//! Plan admitted local edits in a host that exchanges messages with its worker.

use super::*;
use crate::brickmap::BrickmapDomain;
use crate::platform::Panicked;

/// What the caller can already prove about a target brick's occupancy.
///
/// `Empty` applies only to cells listed in a target's `known` set. The caller
/// must have a proof that the target field has no zero crossing in that brick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KnownOccupancy {
    #[default]
    Unknown,
    /// A listed target cell is already proven to contain no surface and the
    /// edit cannot create one there.
    Empty,
}

pub struct EditPlanTarget {
    pub level: usize,
    pub domain: BrickmapDomain,
    pub cells: Vec<u32>,
    /// Target cells the caller can already prove empty.
    pub known: Vec<u32>,
}

pub struct EditPlanRequest {
    pub revision: RevisionRef,
    pub targets: Vec<EditPlanTarget>,
    pub alias_duplicates: bool,
    pub known: KnownOccupancy,
}

/// Split one external worker request into independent cell shards.
///
/// Cells are split contiguously per target level. The target's known-empty
/// hints follow their cells, so no shard loses a proof or receives a hint for a
/// cell it does not plan. Empty shards are omitted; callers must use the
/// returned length when matching replies.
pub fn split_edit_request(request: EditPlanRequest, shards: usize) -> Vec<EditPlanRequest> {
    let EditPlanRequest {
        revision,
        targets,
        alias_duplicates,
        known: _,
    } = request;
    let shard_count = shards.max(1);
    let mut shards: Vec<Vec<EditPlanTarget>> = (0..shard_count).map(|_| Vec::new()).collect();
    for target in targets {
        let EditPlanTarget {
            level,
            domain,
            cells,
            known,
        } = target;
        if cells.is_empty() {
            continue;
        }
        let known = known.into_iter().collect::<std::collections::HashSet<_>>();
        let base = cells.len() / shard_count;
        let remainder = cells.len() % shard_count;
        let mut start = 0;
        for (index, shard) in shards.iter_mut().enumerate() {
            let take = base + usize::from(index < remainder);
            if take == 0 {
                continue;
            }
            let end = start + take;
            let cells = cells[start..end].to_vec();
            let known = if known.is_empty() {
                Vec::new()
            } else {
                cells
                    .iter()
                    .copied()
                    .filter(|cell| known.contains(cell))
                    .collect()
            };
            shard.push(EditPlanTarget {
                level,
                domain,
                cells,
                known,
            });
            start = end;
        }
    }
    shards
        .into_iter()
        .filter_map(|targets| {
            if targets.is_empty() {
                return None;
            }
            let known = if targets.iter().any(|target| !target.known.is_empty()) {
                KnownOccupancy::Empty
            } else {
                KnownOccupancy::Unknown
            };
            Some(EditPlanRequest {
                revision: revision.clone(),
                targets,
                alias_duplicates,
                known,
            })
        })
        .collect()
}

impl ClipmapStream {
    /// When enabled, callers must take and complete the request or disable
    /// offloading to resume the serial planner.
    pub fn set_external_edit_planning(&mut self, enabled: bool) {
        self.external_edit_planning =
            enabled && !self.gpu_classify && self.platform.executor().is_none();
        if !self.external_edit_planning {
            if let Some(update) = self.pending.as_mut() {
                update.external_plan_requested = false;
            }
        }
    }

    pub fn waiting_for_edit_plan(&self) -> bool {
        self.external_edit_planning
            && self
                .pending
                .as_ref()
                .is_some_and(|update| update.external_plan_requested)
    }

    pub fn take_edit_plan_request(&mut self) -> Option<EditPlanRequest> {
        if !self.external_edit_planning {
            return None;
        }
        let update = self.pending.as_mut()?;
        if update.external_plan_requested || !update.can_offload_edit(self.edit_offload_min_cells) {
            return None;
        }
        let revision = update.revision.clone()?;
        let proof = update.empty_proof.as_ref();
        let targets = update
            .levels
            .iter()
            .enumerate()
            .filter(|(_, level)| !level.direct_cells.is_empty())
            .map(|(index, level)| {
                let domain = update.clipmap.level(index as u32)?.domain().ok()?;
                let known_cells = level
                    .direct_cells
                    .iter()
                    .copied()
                    .filter(|&cell| {
                        proof.is_some_and(|proof| {
                            proof.empties(&domain.brick_aabb(cell), domain.h())
                        })
                    })
                    .collect::<Vec<_>>();
                Some(EditPlanTarget {
                    level: index,
                    domain,
                    cells: level.direct_cells.clone(),
                    known: known_cells,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let known = if targets.iter().any(|target| !target.known.is_empty()) {
            KnownOccupancy::Empty
        } else {
            KnownOccupancy::Unknown
        };
        update.external_plan_requested = true;
        Some(EditPlanRequest {
            revision,
            targets,
            alias_duplicates: self.edit_alias_coincident,
            known,
        })
    }

    /// Only the stream assigns slots and mutates the pending or published grid.
    pub fn complete_edit_plan(&mut self, revision: u64, bricks: Vec<PreparedBrick>) -> bool {
        if !self.external_edit_planning {
            return false;
        }
        let Some(update) = self
            .pending
            .as_mut()
            .filter(|update| update.external_plan_requested && update.revision_number == revision)
        else {
            return false;
        };
        let dirty: BTreeSet<_> = update
            .levels
            .iter()
            .enumerate()
            .flat_map(|(level, pending)| {
                pending.direct_cells.iter().map(move |&cell| (level, cell))
            })
            .collect();
        let edit_count = update
            .revision
            .as_ref()
            .map_or(0, |revision| revision.list.len());
        let mut seen = BTreeSet::new();
        let mut sources = BTreeSet::new();
        for brick in &bricks {
            if !dirty.contains(&(brick.level, brick.cell))
                || !seen.insert((brick.level, brick.cell))
                || brick.active.iter().any(|&id| id as usize >= edit_count)
                || brick
                    .bounds
                    .0
                    .partial_cmp(&brick.bounds.1)
                    .is_none_or(|order| order.is_gt())
            {
                return false;
            }
            let Some(domain) = update
                .clipmap
                .level(brick.level as u32)
                .and_then(|level| level.domain().ok())
            else {
                return false;
            };
            let key = world_brick(&domain, brick.cell);
            if let Some(source) = brick.alias_of {
                if source != key || !sources.contains(&source) {
                    return false;
                }
            } else {
                sources.insert(key);
            }
        }
        self.stats.empty += dirty.len().saturating_sub(bricks.len()) as u64;
        update.external_plan_requested = false;
        for level in &mut update.levels {
            level.direct_cells.clear();
        }
        update.prepared_edit = bricks.into();
        true
    }
}

/// A warm planner and memoized base-active lists owned by a single worker.
#[derive(Default)]
pub struct EditPlanner {
    planner: Option<CellPlanner>,
    base_active: HashMap<BaseActiveKey, BaseActiveEntry>,
    last_timings: WorkerTimings,
}

impl EditPlanner {
    pub fn plan(&mut self, request: EditPlanRequest) -> Result<Vec<PreparedBrick>, ClipmapError> {
        // This method is already running off the viewer thread. Use the same
        // planning path as native with one worker and a retained cache.
        self.plan_with_clock(request, None)
    }

    /// [`Self::plan`] while also filling [`Self::last_timings`] phase data.
    pub fn plan_timed(
        &mut self,
        request: EditPlanRequest,
        clock: &dyn Clock,
    ) -> Result<Vec<PreparedBrick>, ClipmapError> {
        self.plan_with_clock(request, Some(clock))
    }

    fn plan_with_clock(
        &mut self,
        request: EditPlanRequest,
        clock: Option<&dyn Clock>,
    ) -> Result<Vec<PreparedBrick>, ClipmapError> {
        let result = prepare_local_edit(
            self.planner.take(),
            std::mem::take(&mut self.base_active),
            request.revision,
            request.targets,
            &AtomicBool::new(false),
            request.alias_duplicates,
            request.known,
            1,
            &Inline,
            clock,
        )?
        .expect("the worker cannot be cancelled inside this call");
        self.planner = Some(result.planner);
        self.base_active = result.base_active;
        self.last_timings = result.timings;
        Ok(result.bricks.into())
    }

    /// Phase breakdown of the most recent [`Self::plan`] call.
    pub fn last_timings(&self) -> WorkerTimings {
        self.last_timings
    }
}

struct Inline;

impl Executor for Inline {
    fn available_parallelism(&self) -> usize {
        1
    }

    fn run_workers(&self, count: usize, task: &(dyn Fn(usize) + Sync)) -> Result<(), Panicked> {
        for index in 0..count {
            task(index);
        }
        Ok(())
    }

    fn spawn(&self, _name: &str, _task: Box<dyn FnOnce() + Send>) -> Result<Box<dyn Task>, String> {
        Err("edit worker already runs in its own browser thread".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EditList, Node, revision::SceneRevision};

    fn request() -> EditPlanRequest {
        let revision = Arc::new(SceneRevision::from_list(
            7,
            EditList::new(Node::sphere(1.0)),
        ));
        let first = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, 1.0).unwrap();
        let second = BrickmapDomain::new(Vec3::new(4.0, 0.0, 0.0), BRICK_GRID, 0.5).unwrap();
        EditPlanRequest {
            revision,
            targets: vec![
                EditPlanTarget {
                    level: 0,
                    domain: first,
                    cells: (0..11).collect(),
                    known: vec![1, 3, 9],
                },
                EditPlanTarget {
                    level: 1,
                    domain: second,
                    cells: vec![20, 21, 22],
                    known: Vec::new(),
                },
            ],
            alias_duplicates: true,
            known: KnownOccupancy::Empty,
        }
    }

    #[test]
    fn sharding_preserves_every_cell_and_proof() {
        use std::collections::HashSet;

        let mut seen = HashSet::new();
        let mut seen_known = HashSet::new();
        let shards = split_edit_request(request(), 3);
        assert_eq!(shards.len(), 3);
        for shard in &shards {
            for target in &shard.targets {
                for &cell in &target.cells {
                    assert!(
                        seen.insert((target.level, cell)),
                        "cell {cell} on level {} appeared twice",
                        target.level
                    );
                }
                for &cell in &target.known {
                    assert!(target.cells.contains(&cell));
                    assert!(seen_known.insert((target.level, cell)));
                }
            }
            let has_known = shard.targets.iter().any(|target| !target.known.is_empty());
            assert_eq!(shard.known == KnownOccupancy::Empty, has_known);
            assert!(shard.targets.iter().all(|target| !target.cells.is_empty()));
            assert_eq!(shard.revision.number, 7);
        }
        assert_eq!(seen.len(), 14);
        assert_eq!(seen_known.len(), 3);

        let spread = split_edit_request(request(), 20);
        assert_eq!(spread.len(), 11);
        for shard in &spread {
            assert!(shard.targets.iter().all(|target| target.cells.len() == 1));
        }
    }
}
