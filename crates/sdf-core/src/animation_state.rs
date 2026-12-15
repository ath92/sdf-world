//! Desired, admitted, and published state for continuous animation.
//!
//! Animation produces a new desired pose every simulation tick, while the
//! renderer can publish at most one coherent revision at a time. Treating the
//! latest command as the next transaction is wrong for two reasons:
//!
//! - **Redundant samples must coalesce.** A drag of 16 handles at 60 Hz is 960
//!   replacements per second, but one target per tick. [`AuthoredState`] keeps
//!   one current spec per stable handle, so the target never accumulates
//!   intermediate poses.
//! - **Invalidation is relative to the base of the next transaction.** If an
//!   in-flight target is rejected, commands arriving while it baked were never
//!   published. The next admission must diff the *published* state against the
//!   latest desired state, not the last two input events. [`RevisionDriver`]
//!   keeps those snapshots explicitly and re-derives the difference.
//!
//! Ordering is preserved by construction: [`AuthoredState`] is an ordered list
//! plus a handle map, so add/remove/undo keep their semantic order while a
//! transform keeps its fold position. Adds and removes are never coalesced
//! away; only repeated parameter changes to one handle collapse.
//!
//! See `docs/continuous-animation-plan.md` milestones B and D.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::edit::{EditList, EditOp};
use crate::material::MaterialId;
use crate::math::Aabb;
use crate::revision::{
    ChangeKind, EditChange, EditHandle, RevisionPrep, RevisionRef, SceneRevision, influence,
};
use crate::scene::Node;

/// Maximum authored suffix one driver will accept before it reports backpressure.
pub const MAX_AUTHORED_EDITS: usize = 4096;
/// Undo entries kept per driver. Replacing one handle coalesces, so a drag does
/// not grow this; a long animation that also edits structure eventually drops
/// its oldest undo entries instead of growing without bound.
pub const MAX_UNDO_HISTORY: usize = 256;

/// One authored edit's current state.
#[derive(Clone, Debug, PartialEq)]
pub struct EditSpec {
    pub op: EditOp,
    pub node: Node,
    pub material: Option<MaterialId>,
}

impl EditSpec {
    pub fn new(op: EditOp, node: Node) -> Self {
        Self {
            op,
            node,
            material: None,
        }
    }

    pub fn with_material(mut self, material: Option<MaterialId>) -> Self {
        self.material = material;
        self
    }

    /// Blend-expanded world influence.
    pub fn influence(&self) -> Aabb {
        influence(self.op, &self.node)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Undo {
    /// Undo of an add: drop the handle again.
    Remove(EditHandle),
    /// Undo of a remove: put the edit back at its old position.
    Reinsert {
        index: usize,
        handle: EditHandle,
        spec: EditSpec,
    },
    /// Undo of a replace: restore the previous spec.
    Restore { handle: EditHandle, spec: EditSpec },
}

/// An ordered authored suffix with stable handles.
///
/// This is the latest desired state, not necessarily the published one: the
/// driver keeps a separate copy for each role.
#[derive(Clone, Debug)]
pub struct AuthoredState {
    order: Vec<EditHandle>,
    specs: BTreeMap<EditHandle, EditSpec>,
    history: Vec<Undo>,
    next_handle: EditHandle,
    /// Bumped on every mutation, so a caller can tell whether a fresh
    /// admission is needed without comparing whole node trees.
    sequence: u64,
    history_dropped: u64,
}

impl Default for AuthoredState {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for AuthoredState {
    /// Only the authored content matters. Two states that produce the same
    /// ordered list are equal even if one has more undo history or has allocated
    /// a higher handle; otherwise a failed target would never look converged.
    fn eq(&self, other: &Self) -> bool {
        self.order == other.order && self.specs == other.specs
    }
}

impl AuthoredState {
    pub fn new() -> Self {
        Self {
            order: Vec::new(),
            specs: BTreeMap::new(),
            history: Vec::new(),
            next_handle: 1,
            sequence: 0,
            history_dropped: 0,
        }
    }

    /// Start from an already authored suffix, as a viewer does when it adopts
    /// the published revision.
    pub fn from_edits(edits: impl IntoIterator<Item = (EditHandle, EditOp, Node)>) -> Self {
        let mut state = Self::new();
        for (handle, op, node) in edits {
            assert!(
                handle != 0 && handle != EditHandle::MAX,
                "invalid authored handle"
            );
            assert!(
                !state.specs.contains_key(&handle),
                "duplicate authored handle"
            );
            state.order.push(handle);
            state.specs.insert(handle, EditSpec::new(op, node));
            state.next_handle = state.next_handle.max(handle + 1);
        }
        state.sequence = 1;
        state
    }

    pub fn order(&self) -> &[EditHandle] {
        &self.order
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub fn spec(&self, handle: EditHandle) -> Option<&EditSpec> {
        self.specs.get(&handle)
    }

    pub fn iter(&self) -> impl Iterator<Item = (EditHandle, &EditSpec)> + '_ {
        self.specs.iter().map(|(handle, spec)| (*handle, spec))
    }

    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    pub fn history_dropped(&self) -> u64 {
        self.history_dropped
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    fn push_history(&mut self, undo: Undo) {
        // Repeated transforms of one handle collapse to one undo step: undo
        // returns to the pose before the drag, not to the previous sample.
        if let Some(Undo::Restore { handle: last, .. }) = self.history.last() {
            if let Undo::Restore { handle, .. } = &undo {
                if last == handle {
                    return;
                }
            }
        }
        self.history.push(undo);
        if self.history.len() > MAX_UNDO_HISTORY {
            self.history.remove(0);
            self.history_dropped += 1;
        }
    }

    /// Append an edit. Returns `None` when the authored suffix is at `limit`.
    pub fn add(&mut self, op: EditOp, node: Node, limit: usize) -> Option<EditHandle> {
        if self.order.len() >= limit {
            return None;
        }
        let handle = self.next_handle;
        self.next_handle = self
            .next_handle
            .checked_add(1)
            .expect("edit handles exhausted");
        self.order.push(handle);
        self.specs.insert(handle, EditSpec::new(op, node));
        self.push_history(Undo::Remove(handle));
        self.sequence += 1;
        Some(handle)
    }

    pub fn remove(&mut self, handle: EditHandle) -> bool {
        let Some(index) = self.order.iter().position(|other| *other == handle) else {
            return false;
        };
        self.order.remove(index);
        let Some(spec) = self.specs.remove(&handle) else {
            return false;
        };
        self.push_history(Undo::Reinsert {
            index,
            handle,
            spec,
        });
        self.sequence += 1;
        true
    }

    /// Replace a handle's operator and node in place, keeping its fold position.
    pub fn replace(&mut self, handle: EditHandle, op: EditOp, node: Node) -> bool {
        self.replace_internal(handle, op, node, true)
    }

    /// Simulation samples change desired state without consuming user undo.
    pub fn replace_transient(&mut self, handle: EditHandle, op: EditOp, node: Node) -> bool {
        self.replace_internal(handle, op, node, false)
    }

    fn replace_internal(
        &mut self,
        handle: EditHandle,
        op: EditOp,
        node: Node,
        record_undo: bool,
    ) -> bool {
        let Some(spec) = self.specs.get_mut(&handle) else {
            return false;
        };
        // Moving/replacing an edit keeps the material it already had; material
        // composition is a separate command.
        let fresh = EditSpec::new(op, node).with_material(spec.material);
        if *spec == fresh {
            return false;
        }
        let previous = std::mem::replace(spec, fresh);
        if record_undo {
            self.push_history(Undo::Restore {
                handle,
                spec: previous,
            });
        }
        self.sequence += 1;
        true
    }

    /// Undo the most recent structural or parameter command.
    pub fn undo(&mut self) -> bool {
        let Some(action) = self.history.pop() else {
            return false;
        };
        match action {
            Undo::Remove(handle) => {
                let Some(index) = self.order.iter().position(|other| *other == handle) else {
                    return false;
                };
                self.order.remove(index);
                self.specs.remove(&handle);
            }
            Undo::Reinsert {
                index,
                handle,
                spec,
            } => {
                if self.specs.contains_key(&handle) {
                    return false;
                }
                let index = index.min(self.order.len());
                self.order.insert(index, handle);
                self.specs.insert(handle, spec);
                self.next_handle = self.next_handle.max(handle + 1);
            }
            Undo::Restore { handle, spec } => {
                let Some(current) = self.specs.get_mut(&handle) else {
                    return false;
                };
                *current = spec;
            }
        }
        self.sequence += 1;
        true
    }

    /// Materialize the authored suffix on top of `base`.
    pub fn compose(&self, base: &EditList) -> EditList {
        let mut list = base.clone();
        for handle in &self.order {
            if let Some(spec) = self.specs.get(handle) {
                list.push_with_material(spec.op, spec.node.clone(), spec.material);
            }
        }
        list
    }
}

/// Differences from `published` to `target`, as ordered semantic changes.
///
/// A handle present in both states with a different spec becomes one
/// `Replace`; a handle that disappears becomes one `Remove` with the
/// old-to-new position; a new handle becomes one `Add`. This is derived from
/// the two states, so coalescing, cancellation, and repeated moves cannot lose
/// a change.
pub fn diff_authored(published: &AuthoredState, target: &AuthoredState) -> Vec<EditChange> {
    let target_positions: BTreeMap<EditHandle, usize> = target
        .order
        .iter()
        .enumerate()
        .map(|(position, handle)| (*handle, position))
        .collect();
    let mut changes = Vec::new();

    for (position, handle) in target.order.iter().enumerate() {
        let Some(fresh) = target.specs.get(handle) else {
            continue;
        };
        let new_aabb = Some(fresh.influence());
        match published.specs.get(handle) {
            None => changes.push(EditChange {
                kind: ChangeKind::Add,
                handle: *handle,
                position,
                op: fresh.op,
                old_op: None,
                old_aabb: None,
                new_aabb,
                last: position + 1 == target.order.len(),
                material_changed: false,
            }),
            Some(old) if old != fresh => changes.push(EditChange {
                kind: ChangeKind::Replace,
                handle: *handle,
                position,
                op: fresh.op,
                old_op: Some(old.op),
                old_aabb: Some(old.influence()),
                new_aabb,
                last: position + 1 == target.order.len(),
                material_changed: old.material != fresh.material,
            }),
            Some(_) => {}
        }
    }

    // Removals are positioned by where the survivors would put them. If every
    // edit after the removed handle is also gone, the removal is trailing in the
    // new list, which is what the local proof requires.
    let mut removed: Vec<(usize, EditHandle, &EditSpec)> = Vec::new();
    for (position, handle) in published.order.iter().enumerate() {
        if target.specs.contains_key(handle) {
            continue;
        }
        let Some(spec) = published.specs.get(handle) else {
            continue;
        };
        let new_position = published.order[position + 1..]
            .iter()
            .find_map(|after| target_positions.get(after).copied())
            .unwrap_or(target.order.len());
        removed.push((new_position, *handle, spec));
    }
    removed.sort_by_key(|(position, handle, _)| (*position, *handle));
    for (position, handle, spec) in removed {
        changes.push(EditChange {
            kind: ChangeKind::Remove,
            handle,
            position,
            op: spec.op,
            old_op: Some(spec.op),
            old_aabb: Some(spec.influence()),
            new_aabb: None,
            last: position == target.order.len(),
            material_changed: false,
        });
    }
    changes
}

/// Why a driver refused a command or an admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverError {
    /// The authored suffix reached its configured bound.
    AuthoredFull { limit: usize },
    /// A pose arrived for a handle the driver never authored.
    UnknownHandle(EditHandle),
}

impl std::fmt::Display for DriverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AuthoredFull { limit } => {
                write!(f, "authored suffix is at its {limit}-edit bound")
            }
            Self::UnknownHandle(handle) => write!(f, "unknown edit handle {handle}"),
        }
    }
}

impl std::error::Error for DriverError {}

/// Counters describing admission, cancellation, and convergence.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DriverStats {
    /// Revisions admitted (each becomes one immutable target).
    pub admissions: u64,
    /// `admit` calls deferred because a target was already in flight.
    pub deferred_admissions: u64,
    /// Admissions the consumer confirmed as published.
    pub publications: u64,
    /// Targets abandoned without publishing; their desired work is retained.
    pub cancellations: u64,
    /// Edits in the published-to-target differences admitted.
    pub admitted_changes: u64,
    /// Commands that only changed a handle's parameters.
    pub coalesced_transforms: u64,
    /// A command arrived while a target was in flight.
    pub mutations_in_flight: u64,
    /// Desired state was newer than the target when that target published.
    pub superseded_targets: u64,
    /// Commands or admissions refused because the authored bound was reached.
    pub backpressure: u64,
    /// Undo entries dropped at the history cap.
    pub history_dropped: u64,
    pub max_authored: usize,
}

impl DriverStats {
    fn note_mutation(&mut self, in_flight: bool) {
        if in_flight {
            self.mutations_in_flight += 1;
        }
    }
}

/// One admitted target: an immutable revision plus the state it represents.
#[derive(Clone, Debug)]
struct Admitted {
    revision: RevisionRef,
    target: AuthoredState,
}

/// Owns desired state, the one in-flight target, and the published baseline.
///
/// The queue is bounded structurally: one admitted target, one desired state,
/// and a bounded authored suffix (plus bounded undo history). Meaningful
/// commands are applied to the desired state immediately and in order; they are
/// never discarded to make room for redundant movement samples.
pub struct RevisionDriver {
    base_list: EditList,
    desired: AuthoredState,
    published: AuthoredState,
    admitted: Option<Admitted>,
    /// One target prepared ahead of the in-flight revision. Promoted by
    /// `on_published` so the renderer can start its worker before the current
    /// frame renders.
    queued: Option<Admitted>,
    next_revision: u64,
    published_number: u64,
    max_authored: usize,
    stats: DriverStats,
    last_cancellation: Option<String>,
    /// Index over the last admitted composed list, refit when only parameters
    /// changed. Adds and removes reorder the list, so they rebuild.
    index_cache: Option<crate::edit_index::EditIndex>,
    /// Authored state the cached index was built for.
    index_authored: Option<AuthoredState>,
}

impl RevisionDriver {
    pub fn new(base_list: EditList) -> Self {
        Self::with_limit(base_list, MAX_AUTHORED_EDITS)
    }

    pub fn with_limit(base_list: EditList, max_authored: usize) -> Self {
        Self {
            base_list,
            desired: AuthoredState::new(),
            published: AuthoredState::new(),
            admitted: None,
            queued: None,
            next_revision: 0,
            published_number: 0,
            max_authored,
            stats: DriverStats::default(),
            last_cancellation: None,
            index_cache: None,
            index_authored: None,
        }
    }

    /// Adopt an already published revision as the baseline.
    ///
    /// Used when a viewer switches a renderer between an interactive session and
    /// an animation: the first driver target diffs against what is on screen.
    pub fn from_published(base_list: EditList, revision: &SceneRevision) -> Self {
        assert!(
            revision.matches_base(&base_list),
            "revision does not match driver base or authored handles"
        );
        let mut state = AuthoredState::new();
        for (edit, handle) in revision.list.edits()[revision.base_len..]
            .iter()
            .zip(&revision.authored)
        {
            state.order.push(*handle);
            state.specs.insert(
                *handle,
                EditSpec::new(edit.op, edit.node.clone()).with_material(edit.material),
            );
            state.next_handle = state.next_handle.max(handle + 1);
        }
        let mut driver = Self::new(base_list);
        driver.next_revision = revision.number;
        driver.published_number = revision.number;
        driver.published = state.clone();
        driver.desired = state;
        driver
    }

    pub fn desired(&self) -> &AuthoredState {
        &self.desired
    }

    pub fn published(&self) -> &AuthoredState {
        &self.published
    }

    pub fn has_target(&self) -> bool {
        self.admitted.is_some()
    }

    pub fn target_revision(&self) -> Option<u64> {
        self.admitted
            .as_ref()
            .map(|admitted| admitted.revision.number)
    }

    pub fn published_revision(&self) -> u64 {
        self.published_number
    }

    pub fn last_cancellation(&self) -> Option<&str> {
        self.last_cancellation.as_deref()
    }

    pub fn stats(&self) -> &DriverStats {
        &self.stats
    }

    /// True when the renderer has caught up with the latest desired state.
    pub fn is_converged(&self) -> bool {
        self.admitted.is_none() && self.queued.is_none() && self.desired == self.published
    }

    pub fn add(&mut self, op: EditOp, node: Node) -> Result<EditHandle, DriverError> {
        let in_flight = self.admitted.is_some();
        match self.desired.add(op, node, self.max_authored) {
            Some(handle) => {
                self.stats.note_mutation(in_flight);
                self.stats.max_authored = self.stats.max_authored.max(self.desired.len());
                Ok(handle)
            }
            None => {
                self.stats.backpressure += 1;
                Err(DriverError::AuthoredFull {
                    limit: self.max_authored,
                })
            }
        }
    }

    pub fn remove(&mut self, handle: EditHandle) -> bool {
        let in_flight = self.admitted.is_some();
        let removed = self.desired.remove(handle);
        if removed {
            self.stats.note_mutation(in_flight);
        }
        removed
    }

    /// Replace a handle's current pose. Repeated calls before admission
    /// coalesce into one change.
    pub fn replace(&mut self, handle: EditHandle, op: EditOp, node: Node) -> bool {
        let in_flight = self.admitted.is_some();
        let replaced = self.desired.replace(handle, op, node);
        if replaced {
            self.stats.note_mutation(in_flight);
            self.stats.coalesced_transforms += 1;
        }
        replaced
    }

    /// Apply an animation pose while preserving the user's undo history.
    pub fn replace_transient(&mut self, handle: EditHandle, op: EditOp, node: Node) -> bool {
        let in_flight = self.admitted.is_some();
        let replaced = self.desired.replace_transient(handle, op, node);
        if replaced {
            self.stats.note_mutation(in_flight);
            self.stats.coalesced_transforms += 1;
        }
        replaced
    }

    /// Apply a simulation sample's poses in order.
    pub fn apply_poses(&mut self, poses: &[crate::animation_workload::MoverPose]) -> usize {
        let mut applied = 0;
        for pose in poses {
            if self.replace_transient(pose.handle, pose.op, pose.node()) {
                applied += 1;
            }
        }
        applied
    }

    /// Apply one complete simulation sample, including a moving cutter.
    ///
    /// The cutter is a single trailing `Subtract` replacement, which is exactly
    /// the shape the local interval proof handles. Applying it through
    /// [`Self::replace_transient`] keeps simulation poses out of user undo.
    pub fn apply_sample(&mut self, sample: &crate::animation_workload::AnimationSample) -> usize {
        let mut applied = self.apply_poses(&sample.movers);
        if let Some(cutter) = &sample.cutter {
            if self.replace_transient(cutter.handle, EditOp::Subtract, cutter.node()) {
                applied += 1;
            }
        }
        applied
    }

    pub fn undo(&mut self) -> bool {
        let in_flight = self.admitted.is_some();
        let undone = self.desired.undo();
        if undone {
            self.stats.note_mutation(in_flight);
        }
        undone
    }

    /// Admit the latest desired state as one immutable target.
    ///
    /// Returns `Ok(None)` while a target is in flight: the plan prefers
    /// finishing a bounded admitted target over canceling it every tick, which
    /// would starve publication forever. The desired state keeps changing while
    /// it bakes; the next admission diffs from whatever published.
    pub fn admit(&mut self) -> Result<Option<RevisionRef>, DriverError> {
        self.admit_internal(false)
    }

    /// Prepare one target ahead of the in-flight revision. This lets the
    /// renderer start the next edit worker before the current frame renders.
    pub fn admit_ahead(&mut self) -> Result<Option<RevisionRef>, DriverError> {
        self.admit_internal(true)
    }

    fn admit_internal(&mut self, allow_ahead: bool) -> Result<Option<RevisionRef>, DriverError> {
        if self.queued.is_some() || (self.admitted.is_some() && !allow_ahead) {
            self.stats.deferred_admissions += 1;
            return Ok(None);
        }
        let baseline = self
            .admitted
            .as_ref()
            .map(|admitted| &admitted.target)
            .unwrap_or(&self.published);
        let changes = diff_authored(baseline, &self.desired);
        if changes.is_empty() {
            return Ok(None);
        }
        self.next_revision = self
            .next_revision
            .checked_add(1)
            .expect("revision generations exhausted");
        let list = self.desired.compose(&self.base_list);
        let authored = self.desired.order.clone();
        // A replacement keeps the order, so the cached index can refit. An add,
        // remove, or reordering changes the spatial partition's leaf contents.
        let refit_positions = match (&self.index_cache, &self.index_authored) {
            (Some(cache), Some(previous))
                if cache.len() == list.len()
                    && !cache.should_rebuild()
                    && previous.order == self.desired.order =>
            {
                Some(
                    self.desired
                        .order
                        .iter()
                        .enumerate()
                        .filter(|(_, handle)| {
                            previous.spec(**handle) != self.desired.spec(**handle)
                        })
                        .map(|(position, _)| self.base_list.len() + position)
                        .collect::<Vec<usize>>(),
                )
            }
            _ => None,
        };
        let (index, prep) = match refit_positions {
            Some(positions) => {
                let mut index = self.index_cache.clone().expect("checked");
                let refit = index.refit(&list, &positions);
                (
                    index,
                    RevisionPrep {
                        edits: list.len(),
                        index_refit_edits: refit.edited,
                        index_rebuilt: false,
                    },
                )
            }
            None => (
                crate::edit_index::EditIndex::build(&list),
                RevisionPrep {
                    edits: list.len(),
                    index_refit_edits: 0,
                    index_rebuilt: true,
                },
            ),
        };
        self.index_cache = Some(index.clone());
        self.index_authored = Some(self.desired.clone());
        let revision = Arc::new(SceneRevision::assemble(
            self.next_revision,
            list,
            index,
            self.base_list.len(),
            changes.clone(),
            authored,
            prep,
        ));
        self.stats.admissions += 1;
        self.stats.admitted_changes += changes.len() as u64;
        let target = self.desired.clone();
        let admitted = Admitted {
            revision: revision.clone(),
            target,
        };
        if self.admitted.is_some() {
            self.queued = Some(admitted);
        } else {
            self.admitted = Some(admitted);
        }
        self.last_cancellation = None;
        Ok(Some(revision))
    }

    /// Confirm that `revision` (or a later one) published.
    ///
    /// When the newest desired state moved on while the target baked, the target
    /// still counts as published; the difference to the newest state remains
    /// queued in `desired` and becomes the next admission.
    pub fn on_published(&mut self, revision: u64) -> bool {
        let Some(admitted) = self.admitted.as_ref() else {
            return false;
        };
        if admitted.revision.number > revision {
            return false;
        }
        let admitted = self.admitted.take().expect("checked");
        if self.desired != admitted.target {
            self.stats.superseded_targets += 1;
        }
        self.published_number = admitted.revision.number;
        self.published = admitted.target;
        self.admitted = self.queued.take();
        self.stats.publications += 1;
        true
    }

    /// Abandon the in-flight target without publishing it.
    ///
    /// Desired state is untouched, so the next admission recomputes the
    /// difference from the published baseline. This is the rebase path: a
    /// rejected or canceled target cannot drop work that was never published.
    pub fn on_canceled(&mut self, reason: impl Into<String>) {
        if self.admitted.take().is_some() {
            self.stats.cancellations += 1;
        }
        self.queued = None;
        self.last_cancellation = Some(reason.into());
    }

    /// Desired edits that a fresh admission would publish, for diagnostics.
    pub fn pending_changes(&self) -> Vec<EditChange> {
        diff_authored(&self.published, &self.desired)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use crate::revision::{EditSession, RevisionScope};

    fn sphere(x: f64, r: f64) -> Node {
        Node::translate(Vec3::new(x, 0.0, 0.0), Node::sphere(r))
    }

    fn base() -> EditList {
        EditList::new(Node::cuboid(Vec3::splat(100.0)))
    }

    #[test]
    fn one_target_coalesces_redundant_moves() {
        let mut driver = RevisionDriver::new(base());
        let handle = driver.add(EditOp::Union, sphere(1.0, 0.5)).expect("add");
        let first = driver.admit().expect("admit").expect("revision");
        assert_eq!(first.changes.len(), 1);
        assert_eq!(first.changes[0].kind, ChangeKind::Add);
        // A hundred poses arrive while the first target bakes.
        for step in 0..100 {
            driver.replace(handle, EditOp::Union, sphere(1.0 + step as f64 * 0.01, 0.5));
        }
        assert!(driver.has_target());
        assert!(driver.admit().expect("deferred").is_none());
        assert_eq!(driver.stats().deferred_admissions, 1);
        assert!(driver.on_published(first.number));
        assert!(!driver.has_target());
        assert_eq!(driver.desired().len(), 1);
        // The next target carries one replace from the published baseline, not
        // one per intermediate sample.
        let second = driver.admit().expect("admit").expect("revision");
        assert_eq!(second.changes.len(), 1);
        assert_eq!(second.changes[0].kind, ChangeKind::Replace);
        assert_eq!(second.changes[0].old_aabb.expect("old").center().x, 1.0);
        assert!((second.changes[0].new_aabb.expect("new").center().x - 1.99).abs() < 1e-12);
    }

    #[test]
    fn canceled_target_is_rebased_on_the_published_state() {
        let mut driver = RevisionDriver::new(base());
        let handle = driver.add(EditOp::Union, sphere(1.0, 0.5)).expect("add");
        let _first = driver.admit().expect("admit").expect("revision");
        // A newer pose arrives while the target bakes, then the target fails.
        driver.replace(handle, EditOp::Union, sphere(4.0, 0.5));
        driver.on_canceled("atlas full");
        assert!(!driver.has_target());
        assert_eq!(driver.published().len(), 0);
        // The next admission must contain the original add at the newest pose,
        // not a replace of a revision that never published.
        let retry = driver.admit().expect("admit").expect("revision");
        assert_eq!(retry.changes.len(), 1);
        assert_eq!(retry.changes[0].kind, ChangeKind::Add);
        assert_eq!(retry.changes[0].new_aabb.expect("new").center().x, 4.0);
        assert_eq!(driver.stats().cancellations, 1);
    }

    #[test]
    fn add_then_remove_before_publication_has_no_net_change() {
        let mut driver = RevisionDriver::new(base());
        let handle = driver.add(EditOp::Union, sphere(1.0, 0.5)).expect("add");
        assert!(driver.remove(handle));
        assert!(driver.admit().expect("admit").is_none());
        assert!(driver.desired().is_empty());
        assert!(driver.is_converged());
    }

    #[test]
    fn remove_then_recreate_keeps_both_semantic_changes() {
        let mut driver = RevisionDriver::new(base());
        let first = driver.add(EditOp::Union, sphere(1.0, 0.5)).expect("add");
        let revision = driver.admit().expect("admit").expect("revision");
        driver.on_published(revision.number);
        assert!(driver.remove(first));
        let second = driver.add(EditOp::Union, sphere(2.0, 0.4)).expect("add");
        let next = driver.admit().expect("admit").expect("revision");
        let kinds: Vec<(ChangeKind, EditHandle)> = next
            .changes
            .iter()
            .map(|change| (change.kind, change.handle))
            .collect();
        assert_eq!(
            kinds,
            vec![(ChangeKind::Add, second), (ChangeKind::Remove, first)]
        );
    }

    #[test]
    fn parameter_updates_refit_the_index_and_structural_updates_rebuild() {
        let mut driver = RevisionDriver::new(base());
        let first = driver.add(EditOp::Union, sphere(1.0, 0.4)).expect("add");
        let revision = driver.admit().expect("admit").expect("revision");
        assert!(
            revision.prep.index_rebuilt,
            "the first target builds the index"
        );
        driver.on_published(revision.number);
        driver.replace(first, EditOp::Union, sphere(2.0, 0.4));
        let moved = driver.admit().expect("admit").expect("revision");
        assert!(!moved.prep.index_rebuilt, "a replace must refit");
        assert_eq!(moved.prep.index_refit_edits, 1);
        driver.on_published(moved.number);
        driver.add(EditOp::Union, sphere(-3.0, 0.4)).expect("add");
        let added = driver.admit().expect("admit").expect("revision");
        assert!(added.prep.index_rebuilt, "an add must rebuild");
    }

    #[test]
    fn authored_bound_reports_backpressure_and_changes_nothing() {
        let mut driver = RevisionDriver::with_limit(base(), 2);
        assert!(driver.add(EditOp::Union, sphere(1.0, 0.5)).is_ok());
        assert!(driver.add(EditOp::Union, sphere(2.0, 0.5)).is_ok());
        let error = driver
            .add(EditOp::Union, sphere(3.0, 0.5))
            .expect_err("full");
        assert_eq!(error, DriverError::AuthoredFull { limit: 2 });
        assert_eq!(driver.desired().len(), 2);
        assert_eq!(driver.stats().backpressure, 1);
    }

    #[test]
    fn ordering_survives_remove_then_append() {
        let mut driver = RevisionDriver::new(base());
        let a = driver.add(EditOp::Union, sphere(1.0, 0.5)).expect("add");
        let b = driver.add(EditOp::Subtract, sphere(2.0, 0.3)).expect("add");
        assert!(driver.remove(a));
        let c = driver.add(EditOp::Union, sphere(3.0, 0.2)).expect("add");
        assert_eq!(driver.desired().order(), &[b, c]);
        let revision = driver.admit().expect("admit").expect("revision");
        // a was never published, so it is not a change at all; b and c are adds
        // in their authored order.
        assert_eq!(revision.changes.len(), 2);
        assert_eq!(revision.changes[0].handle, b);
        assert_eq!(revision.changes[1].handle, c);
        assert_eq!(revision.scope, RevisionScope::Batch);
    }

    #[test]
    fn single_trailing_replace_is_local_and_multi_is_conservative() {
        let mut driver = RevisionDriver::new(base());
        let handle = driver.add(EditOp::Union, sphere(1.0, 0.5)).expect("add");
        let first = driver.admit().expect("admit").expect("revision");
        driver.on_published(first.number);
        driver.replace(handle, EditOp::Union, sphere(1.5, 0.5));
        let local = driver.admit().expect("admit").expect("revision");
        assert_eq!(local.scope, RevisionScope::Local);
        driver.on_published(local.number);

        let second = driver.add(EditOp::Union, sphere(-2.0, 0.5)).expect("add");
        let batch = driver.admit().expect("admit").expect("revision");
        driver.on_published(batch.number);
        driver.replace(handle, EditOp::Union, sphere(1.7, 0.5));
        driver.replace(second, EditOp::Union, sphere(-2.4, 0.5));
        let multi = driver.admit().expect("admit").expect("revision");
        assert_eq!(multi.changes.len(), 2);
        // Two hard union movers appended after the static world are one
        // trailing union batch: the interval proof covers every operand.
        assert_eq!(multi.scope, RevisionScope::Batch);
    }

    #[test]
    fn a_later_operation_makes_a_multi_handle_batch_conservative() {
        let mut driver = RevisionDriver::new(base());
        let a = driver.add(EditOp::Union, sphere(1.0, 0.4)).expect("add");
        let b = driver.add(EditOp::Union, sphere(-1.0, 0.4)).expect("add");
        driver
            .add(
                EditOp::Subtract,
                Node::translate(Vec3::new(5.0, 0.0, 0.0), Node::sphere(0.5)),
            )
            .expect("add");
        let first = driver.admit().expect("admit").expect("revision");
        driver.on_published(first.number);
        driver.replace(a, EditOp::Union, sphere(1.4, 0.4));
        driver.replace(b, EditOp::Union, sphere(-1.4, 0.4));
        let revision = driver.admit().expect("admit").expect("revision");
        assert_eq!(revision.changes.len(), 2);
        assert_eq!(revision.scope, RevisionScope::Conservative);
    }

    #[test]
    fn a_batch_of_trailing_subtractions_is_local() {
        let mut driver = RevisionDriver::new(base());
        let a = driver.add(EditOp::Subtract, sphere(1.0, 0.4)).expect("add");
        let b = driver
            .add(EditOp::Subtract, sphere(-1.0, 0.4))
            .expect("add");
        let first = driver.admit().expect("admit").expect("revision");
        driver.on_published(first.number);
        driver.replace(a, EditOp::Subtract, sphere(1.3, 0.4));
        driver.replace(b, EditOp::Subtract, sphere(-1.3, 0.4));
        let revision = driver.admit().expect("admit").expect("revision");
        assert_eq!(revision.scope, RevisionScope::Batch);
    }

    #[test]
    fn rejected_targets_do_not_starve_and_converge_to_the_final_state() {
        let mut driver = RevisionDriver::new(base());
        let handles: Vec<EditHandle> = (0..4)
            .map(|index| {
                driver
                    .add(EditOp::Union, sphere(index as f64, 0.4))
                    .expect("add")
            })
            .collect();
        // Slow consumer: one target per tick, many desired changes, and every
        // second target is rejected.
        for tick in 0..200 {
            for (slot, handle) in handles.iter().enumerate() {
                let x = slot as f64 + (tick as f64 * 0.01).sin();
                driver.replace(*handle, EditOp::Union, sphere(x, 0.4));
            }
            if let Some(revision) = driver.admit().expect("admit") {
                if tick % 2 == 0 {
                    driver.on_canceled("deliberate");
                } else {
                    // The newest desired state is already ahead of `revision`.
                    assert!(driver.on_published(revision.number));
                }
            }
            assert!(driver.desired().len() == 4);
        }
        // Drain: admit and publish until converged.
        let mut guard = 0;
        while !driver.is_converged() {
            guard += 1;
            assert!(guard < 10, "driver failed to converge");
            if let Some(revision) = driver.admit().expect("admit") {
                driver.on_published(revision.number);
            }
        }
        assert_eq!(driver.desired(), driver.published());
        for (slot, handle) in handles.iter().enumerate() {
            let spec = driver.published().spec(*handle).expect("published");
            let expected_center = slot as f64 + (199.0_f64 * 0.01).sin();
            let actual = spec.influence().center().x;
            assert!((actual - expected_center).abs() < 1e-12);
        }
    }

    #[test]
    fn undo_coalesces_a_drag_and_restores_the_previous_pose() {
        let mut driver = RevisionDriver::new(base());
        let handle = driver.add(EditOp::Union, sphere(1.0, 0.5)).expect("add");
        let revision = driver.admit().expect("admit").expect("revision");
        driver.on_published(revision.number);
        for step in 1..=30 {
            driver.replace(handle, EditOp::Union, sphere(1.0 + step as f64 * 0.1, 0.5));
        }
        assert_eq!(
            driver
                .desired()
                .spec(handle)
                .expect("spec")
                .influence()
                .center()
                .x,
            4.0
        );
        assert!(driver.undo());
        assert_eq!(
            driver
                .desired()
                .spec(handle)
                .expect("spec")
                .influence()
                .center()
                .x,
            1.0
        );
        // The next undo is the add itself.
        assert!(driver.undo());
        assert!(driver.desired().is_empty());
    }

    #[test]
    fn diff_reports_removal_position_and_trailing_flag() {
        let published = AuthoredState::from_edits(vec![
            (1, EditOp::Union, sphere(1.0, 0.4)),
            (2, EditOp::Union, sphere(2.0, 0.4)),
        ]);
        let target = AuthoredState::from_edits(vec![(1, EditOp::Union, sphere(1.0, 0.4))]);
        let changes = diff_authored(&published, &target);
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].kind, ChangeKind::Remove);
        assert_eq!(changes[0].handle, 2);
        assert_eq!(changes[0].position, 1);
        assert!(changes[0].last);
    }

    #[test]
    fn admit_ahead_queues_one_target_and_promotes_it_on_publish() {
        let mut driver = RevisionDriver::new(base());
        let handle = driver.add(EditOp::Union, sphere(1.0, 0.5)).expect("add");
        let first = driver.admit().expect("admit").expect("first");
        driver.replace(handle, EditOp::Union, sphere(1.2, 0.5));
        let second = driver.admit_ahead().expect("ahead").expect("second");
        assert!(driver.has_target());
        assert!(driver.admit().expect("queued").is_none());
        assert!(driver.on_published(first.number));
        assert_eq!(driver.published_revision(), first.number);
        assert_eq!(driver.target_revision(), Some(second.number));
        assert!(driver.on_published(second.number));
        assert_eq!(driver.published_revision(), second.number);
        assert!(driver.is_converged());
    }

    #[test]
    fn driver_from_published_matches_the_frozen_revision() {
        let base = base();
        let mut session = EditSession::from_edit_list(base.clone());
        let handle = session.add(EditOp::Union, sphere(1.0, 0.5));
        session.add(EditOp::Subtract, sphere(2.0, 0.3));
        let revision = session.freeze();
        let driver = RevisionDriver::from_published(base, &revision);
        assert_eq!(driver.published().len(), 2);
        assert!(driver.published().spec(handle).is_some());
        assert!(driver.is_converged());
    }
}
