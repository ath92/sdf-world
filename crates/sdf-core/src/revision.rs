//! Ordered, revisioned edit sessions.
//!
//! The viewer and the scripted workloads mutate a *session* rather than a
//! scene graph: an immutable base plus an ordered list of authored edits that
//! keep a stable handle. A [`SceneRevision`] is the frozen snapshot the
//! renderer publishes: one scene, one dense [`EditList`], one [`EditIndex`],
//! and the ordered changes since the previous revision.
//!
//! The important property for streaming is that an appended edit keeps the base
//! fold untouched. Re-flattening the composed scene (`base ∪ a − b`) can turn a
//! cut nested under a later union into one opaque subtree, which repackages the
//! base tapes and defeats local invalidation. [`EditSession::freeze`] therefore
//! flattens the base once and appends the authored suffix, so a revision's
//! leading edits (and GPU tapes) stay at the same ids.

mod picking;

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::edit::{EditError, EditList, EditOp};
use crate::edit_index::EditIndex;
use crate::material::{MAX_MATERIALS, Material, MaterialError, MaterialId};
use crate::math::Aabb;
use crate::scene::Node;
use crate::{DeformField, Warp};

/// Stable identity of one authored edit.
///
/// Handles are independent of the dense [`crate::edit::EditId`] that indexes a
/// particular [`EditList`]; removing an edit renumbers the list but keeps every
/// surviving handle.
pub type EditHandle = u64;

/// A frozen revision shared by the stream, the GPU corpus, and the viewer.
pub type RevisionRef = Arc<SceneRevision>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeKind {
    Add,
    Remove,
    Replace,
    /// One generated operand changed without reordering the base. The handle
    /// is zero. Its old and new boxes seed a regional rebake of the whole fold.
    Base,
    /// An exact region of changed coordinates, independent of the CSG fold.
    Deform,
}

/// One ordered change between two published revisions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EditChange {
    pub kind: ChangeKind,
    pub handle: EditHandle,
    /// Fold position in the new list (or the removed position).
    pub position: usize,
    /// Operator after the change; for a removal, the removed operator.
    pub op: EditOp,
    /// Operator before the change, for a replacement.
    pub old_op: Option<EditOp>,
    /// World influence box before the change, blend-expanded.
    pub old_aabb: Option<Aabb>,
    /// World influence box after the change, blend-expanded.
    pub new_aabb: Option<Aabb>,
    /// True when this was the last edit of the composed list.
    pub last: bool,
    /// True when only an edit's material changed. Geometry proofs cannot prove
    /// material output unchanged, so this change uses the conservative path.
    pub material_changed: bool,
}

impl EditChange {
    pub fn kind_name(self) -> &'static str {
        match self.kind {
            ChangeKind::Add => "add",
            ChangeKind::Remove => "remove",
            ChangeKind::Replace => "replace",
            ChangeKind::Deform => "deform",
            ChangeKind::Base => "base",
        }
    }

    /// A trailing union or subtraction can use interval dominance when the
    /// operator stays the same.
    pub fn is_local(self) -> bool {
        self.kind == ChangeKind::Deform
            || (self.last || self.kind == ChangeKind::Base)
                && !self.material_changed
                && supports_dominance(self.op)
                && self.old_op.is_none_or(|op| op == self.op)
    }
}

fn supports_dominance(op: EditOp) -> bool {
    match op {
        EditOp::Union | EditOp::Subtract => true,
        EditOp::SmoothUnion { k } | EditOp::SmoothSubtract { k } => k.is_finite() && k >= 0.0,
        EditOp::Intersect | EditOp::SmoothIntersect { .. } => false,
    }
}

/// How much of the published field a revision can disturb.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RevisionScope {
    /// The ordered list is unchanged.
    Unchanged,
    /// One bounded change to the trailing edit; the seed is the old/new
    /// influence boxes plus an interval-dominance proof outside them.
    Local,
    /// Several bounded hard changes inside one homogeneous trailing run, or
    /// an ordered suffix of newly appended unions and subtractions.
    Batch,
    /// Any resident brick may hold a different value.
    Conservative,
}

impl RevisionScope {
    /// True when the stream can restrict invalidation to proven dirty bricks.
    pub fn is_local_like(self) -> bool {
        matches!(self, Self::Local | Self::Batch)
    }

    /// True when the revision carries several proven-local changes.
    pub fn is_batch(self) -> bool {
        self == Self::Batch
    }
}

/// How a revision was prepared, for the performance counters.
///
/// Preparation is reported separately from planning and baking so a run can
/// show whether a still-expensive frame is rewriting the edit index rather than
/// rebaking bricks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RevisionPrep {
    /// Composed edits, base plus authored suffix.
    pub edits: usize,
    /// Changed edits the cached index refitted in place.
    pub index_refit_edits: usize,
    /// True when the index was rebuilt rather than refitted.
    pub index_rebuilt: bool,
}

/// Invalidation scope of a change set.
///
/// Deformations have explicit regions. For CSG, without the target list
/// only a single trailing change can be proven local.
pub fn scope_for(changes: &[EditChange]) -> RevisionScope {
    if changes
        .iter()
        .any(|change| change.kind == ChangeKind::Deform)
    {
        return if changes
            .iter()
            .all(|change| change.kind == ChangeKind::Deform)
        {
            if changes.len() == 1 {
                RevisionScope::Local
            } else {
                RevisionScope::Batch
            }
        } else {
            // A combined mutation has no single CSG dominance certificate.
            RevisionScope::Conservative
        };
    }
    if changes.iter().any(|change| change.material_changed) {
        return RevisionScope::Conservative;
    }
    match changes {
        [] => RevisionScope::Unchanged,
        [change] if change.is_local() => RevisionScope::Local,
        _ => RevisionScope::Conservative,
    }
}

/// Invalidation scope of a change set against the target list.
///
/// Besides the single trailing change, a *batch* of hard changes is local when
/// every changed edit and every edit after the earliest changed position uses
/// the same operator:
///
/// - all unions: the fold is `min(acc, u₁ … uₙ)`. If every changed operand is
///   farther than the published field at a point, none of them can be the
///   minimum, so the result is the unchanged operand's value.
/// - all subtractions: the fold is `max(acc, −u₁ … −uₙ)`, symmetric.
///
/// A newly appended suffix can mix hard and smooth operators. If each new
/// operand leaves the published field unchanged on a brick, applying them in
/// order also leaves it unchanged. Otherwise the brick is re-planned and baked
/// against the complete ordered fold. Smooth operators use a wider dominance
/// threshold and stay out of the homogeneous min/max proof.
pub fn scope_for_list(
    changes: &[EditChange],
    list: &EditList,
    authored_len: usize,
) -> RevisionScope {
    if changes
        .iter()
        .any(|change| change.kind == ChangeKind::Deform || change.material_changed)
    {
        return scope_for(changes);
    }
    match changes {
        [] => RevisionScope::Unchanged,
        [change] if change.is_local() => RevisionScope::Local,
        _ if appended_suffix(changes, list, authored_len)
            || homogeneous_trailing_batch(changes, list, authored_len) =>
        {
            RevisionScope::Batch
        }
        _ => RevisionScope::Conservative,
    }
}

fn appended_suffix(changes: &[EditChange], list: &EditList, authored_len: usize) -> bool {
    let Some(start) = authored_len.checked_sub(changes.len()) else {
        return false;
    };
    let Some(suffix_start) = list.len().checked_sub(changes.len()) else {
        return false;
    };
    changes
        .iter()
        .zip(&list.edits()[suffix_start..])
        .enumerate()
        .all(|(i, (change, edit))| {
            change.kind == ChangeKind::Add
                && change.position == start + i
                && change.old_op.is_none()
                && change.old_aabb.is_none()
                && change
                    .new_aabb
                    .is_some_and(|bounds| bounds.is_finite() && !bounds.is_empty())
                && supports_dominance(change.op)
                && change.op == edit.op
        })
}

fn homogeneous_trailing_batch(
    changes: &[EditChange],
    list: &EditList,
    authored_len: usize,
) -> bool {
    let Some(first) = changes.first() else {
        return false;
    };
    let subtract = first.op.is_subtract();
    let mut earliest = usize::MAX;
    for change in changes {
        if change.op.blend() != 0.0 {
            return false;
        }
        if !matches!(change.op, EditOp::Union | EditOp::Subtract)
            || change.op.is_subtract() != subtract
        {
            return false;
        }
        if change.old_op.is_some_and(|old| old != change.op) {
            return false;
        }
        earliest = earliest.min(change.position);
    }
    if earliest == usize::MAX {
        return false;
    }
    // Change positions are authored-suffix indices; the composed list starts
    // with the flattened base.
    let Some(suffix_start) = list.len().checked_sub(authored_len) else {
        return false;
    };
    let Some(tail) = list.edits().get(suffix_start + earliest..) else {
        return false;
    };
    // An empty tail is fine: the later edits were removed in the same
    // homogeneous batch, so the published tail held only operands of this kind.
    tail.iter().all(|edit| {
        edit.op.blend() == 0.0
            && matches!(edit.op, EditOp::Union | EditOp::Subtract)
            && edit.op.is_subtract() == subtract
    })
}

/// Snapshot of the composed scene at one revision.
#[derive(Clone, Debug)]
pub struct SceneRevision {
    pub number: u64,
    pub scene: Node,
    pub list: EditList,
    pub index: EditIndex,
    /// Number of flattened base edits; authored edit `i` is at `base_len + i`.
    pub base_len: usize,
    pub scope: RevisionScope,
    /// Changes since the previous revision, oldest first.
    pub changes: Vec<EditChange>,
    pub lipschitz: f64,
    /// Stable handles of the authored suffix, in fold order.
    ///
    /// A revision built from a plain list has no authored suffix. Keeping the
    /// handles here lets a canceled target be rebased on the published state
    /// without guessing which handle an edit belonged to.
    pub authored: Vec<EditHandle>,
    pub prep: RevisionPrep,
}

impl SceneRevision {
    /// Validate the immutable base and authored identities before adoption.
    /// Snapshot fields are public, so callers must not trust only their lengths.
    pub(crate) fn matches_base(&self, base: &EditList) -> bool {
        let Some(suffix_len) = self.list.len().checked_sub(self.base_len) else {
            return false;
        };
        self.base_len == base.len()
            && self.authored.len() == suffix_len
            && self.list.edits()[..self.base_len]
                .iter()
                .zip(base.edits())
                .all(|(left, right)| {
                    left.op == right.op
                        && left.node == right.node
                        && left.material == right.material
                })
            && valid_handles(self.authored.iter().copied())
    }

    /// Build a revision from an already flattened list, as a static backend does.
    pub fn from_list(number: u64, list: EditList) -> Self {
        let base_len = list.len();
        Self::build(number, list, base_len, Vec::new(), Vec::new())
    }

    /// Assemble a revision from a composed list and an explicit change set.
    ///
    /// This is the one place that derives scene, index, Lipschitz bound, and
    /// scope together, so a driver that computes its own published-to-target
    /// differences cannot disagree with [`EditSession::freeze`].
    pub fn build(
        number: u64,
        list: EditList,
        base_len: usize,
        changes: Vec<EditChange>,
        authored: Vec<EditHandle>,
    ) -> Self {
        let index = EditIndex::build(&list);
        let prep = RevisionPrep {
            edits: list.len(),
            index_refit_edits: 0,
            index_rebuilt: true,
        };
        Self::assemble(number, list, index, base_len, changes, authored, prep)
    }

    /// Assemble with a caller-provided index, used by the session's refit path.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        number: u64,
        list: EditList,
        index: EditIndex,
        base_len: usize,
        changes: Vec<EditChange>,
        authored: Vec<EditHandle>,
        prep: RevisionPrep,
    ) -> Self {
        let scene = list.to_node();
        let lipschitz = scene.lipschitz();
        let scope = scope_for_list(&changes, &list, authored.len());
        Self {
            number,
            scene,
            list,
            index,
            base_len,
            scope,
            changes,
            lipschitz,
            authored,
            prep,
        }
    }
}

#[derive(Clone)]
struct AuthoredEdit {
    handle: EditHandle,
    op: EditOp,
    node: Node,
    material: Option<MaterialId>,
}

fn valid_handles(handles: impl IntoIterator<Item = EditHandle>) -> bool {
    let mut seen = BTreeSet::new();
    handles
        .into_iter()
        .all(|handle| handle != 0 && handle != EditHandle::MAX && seen.insert(handle))
}

#[derive(Clone)]
enum UndoAction {
    /// Undo of an add: drop the handle.
    Remove(EditHandle),
    /// Undo of a remove: put the edit back at its old position.
    Reinsert { index: usize, edit: AuthoredEdit },
    /// Undo of a replace: restore the previous operator, node, and material.
    Restore {
        handle: EditHandle,
        op: EditOp,
        node: Node,
        material: Option<MaterialId>,
    },
}

/// One map per contiguous group of operands with the same deformation
/// history. The exclusive end is an edit-list position, not a handle. Redo
/// allocates new handles but preserves ordering.
#[derive(Clone, Debug)]
pub struct DeformationState {
    groups: Vec<(usize, Option<Arc<DeformField>>)>,
    lattice_scale: u32,
}

impl DeformationState {
    /// Select the grid for newly deformed operands. Existing fields keep their grid.
    pub fn with_lattice_scale(mut self, scale: u32) -> Self {
        self.lattice_scale = scale;
        self
    }

    pub fn appended(&self, warp: Warp) -> Self {
        self.apply(warp, DeformField::appended)
    }

    /// Keep the tenth map analytic until the pointer is released.
    pub fn preview(&self, warp: Warp) -> Self {
        self.apply(warp, DeformField::preview)
    }

    /// Fold every group's recent maps into its sampled lattice.
    pub fn consolidated(&self) -> Self {
        Self {
            groups: self
                .groups
                .iter()
                .map(|(end, field)| (*end, field.as_ref().map(|f| Arc::new(f.consolidated()))))
                .collect(),
            lattice_scale: self.lattice_scale,
        }
    }

    pub fn needs_consolidation(&self) -> bool {
        self.groups
            .iter()
            .any(|(_, field)| field.as_ref().is_some_and(|f| f.needs_consolidation()))
    }

    fn apply(&self, warp: Warp, append: fn(&DeformField, Warp) -> DeformField) -> Self {
        let identity = DeformField::with_lattice_scale(self.lattice_scale);
        Self {
            lattice_scale: self.lattice_scale,
            groups: self
                .groups
                .iter()
                .map(|(end, field)| {
                    let input = field.as_deref().unwrap_or(&identity);
                    (*end, Some(Arc::new(append(input, warp))))
                })
                .collect(),
        }
    }
}

fn split_map(node: &Node) -> (&Node, Option<&Arc<DeformField>>) {
    match node {
        Node::Deform { field, child } => (child, Some(field)),
        _ => (node, None),
    }
}

fn mapped_node(node: &Node, field: Option<&Arc<DeformField>>) -> Node {
    let child = split_map(node).0.clone();
    match field {
        None => child,
        Some(field) => Node::Deform {
            field: field.clone(),
            child: Box::new(child),
        },
    }
}

/// A generated base with an ordered, handle-addressed authored suffix.
#[derive(Clone)]
pub struct EditSession {
    base: Node,
    /// The base flattened once. Its edit ids never move.
    base_list: EditList,
    edits: Vec<AuthoredEdit>,
    history: Vec<UndoAction>,
    pending: Vec<EditChange>,
    next_handle: EditHandle,
    number: u64,
    /// Highest target generation ever allocated or adopted. Restoring an older
    /// baseline must never recycle a canceled target's cache identity.
    generation: u64,
    /// Index over the last frozen composed list. Replacements refit it in place;
    /// structural changes rebuild it.
    index: EditIndex,
    /// Dense edit positions whose boxes changed since the last freeze.
    dirty_positions: Vec<usize>,
    /// Scene-level immutable material palette, including session-added entries.
    materials: Vec<Material>,
    /// An add, remove, or reinsert reorders the list, so refitting cannot work.
    index_topology_dirty: bool,
}

impl EditSession {
    /// Start a session over `base`, flattening it once.
    pub fn new(base: Node) -> Result<Self, EditError> {
        let base_list = EditList::from_node(&base)?;
        Ok(Self::from_parts(base, base_list))
    }

    /// Start a session from an already flattened ordered base.
    ///
    /// This is the path for generated worlds and any caller that already owns
    /// the product representation: re-flattening the composed scene can turn a
    /// cut nested under a union into an opaque subtree and widen every interval.
    pub fn from_edit_list(base_list: EditList) -> Self {
        let base = base_list.to_node();
        Self::from_parts(base, base_list)
    }

    fn from_parts(base: Node, base_list: EditList) -> Self {
        let materials = base_list.materials().to_vec();
        Self {
            base,
            index: EditIndex::build(&base_list),
            base_list,
            materials,
            edits: Vec::new(),
            history: Vec::new(),
            pending: Vec::new(),
            next_handle: 1,
            number: 0,
            generation: 0,
            dirty_positions: Vec::new(),
            index_topology_dirty: false,
        }
    }

    /// Stage a new generated prefix. The caller
    /// preserves baked edits and deformation in the supplied base. The live
    /// brush suffix, handles and undo log remain independent of the old session.
    pub fn rebased(&self, base: EditList) -> Self {
        self.rebased_region(base, None)
    }

    /// For an edit inside an existing operand, seed only the region in which
    /// a zero crossing can appear or disappear. The stream still verifies
    /// stored distances on occupied bricks outside the seed. Pass None for
    /// transforms or replacements that can affect the complete operand.
    pub fn rebased_region(&self, base: EditList, region: Option<Aabb>) -> Self {
        let mut next = self.clone();
        next.base = base.to_node();
        next.base_list = base;
        next.index_topology_dirty = true;
        next.pending.clear();
        // Keep only a single, finite operand replacement on the local path.
        // Structural changes still require a freshly built renderer.
        if self.pending.is_empty() && self.base_list.len() == next.base_list.len() {
            let mut changed = self
                .base_list
                .edits()
                .iter()
                .zip(next.base_list.edits())
                .enumerate()
                .filter(|(_, (a, b))| a.node != b.node || a.op != b.op || a.material != b.material);
            if let Some((position, (a, b))) = changed.next() {
                if changed.next().is_none()
                    && a.aabb.is_finite()
                    && b.aabb.is_finite()
                    && a.op == b.op
                    && supports_dominance(a.op)
                    && a.material == b.material
                {
                    let margin = next.base_list.max_blend_radius();
                    next.pending.push(EditChange {
                        kind: ChangeKind::Base,
                        handle: 0,
                        position,
                        op: b.op,
                        old_op: Some(a.op),
                        old_aabb: Some(region.unwrap_or(a.aabb).expand(margin)),
                        new_aabb: Some(region.unwrap_or(b.aabb).expand(margin)),
                        last: false,
                        material_changed: false,
                    });
                }
            }
        }
        next
    }

    pub fn base(&self) -> &Node {
        &self.base
    }

    /// The flattened base list, with its stable edit ids.
    pub fn base_list(&self) -> &EditList {
        &self.base_list
    }

    /// The composed list (base plus authored suffix) without freezing a
    /// revision. Renderers use this so a build never re-flattens the scene.
    pub fn composed_list(&self) -> EditList {
        let mut list = self.base_list.clone();
        list.set_materials(self.materials.clone());
        for edit in &self.edits {
            list.push_with_material(edit.op, edit.node.clone(), edit.material);
        }
        list
    }

    /// Cheap stroke checkpoint. Geometry and palettes remain in the session.
    pub fn deformation(&self) -> DeformationState {
        let nodes = self
            .base_list
            .edits()
            .iter()
            .map(|e| &e.node)
            .chain(self.edits.iter().map(|e| &e.node));
        let mut groups: Vec<(usize, Option<Arc<DeformField>>)> = Vec::new();
        for (index, node) in nodes.enumerate() {
            let field = split_map(node).1;
            if let Some((end, _)) = groups.last_mut().filter(|(_, previous)| {
                previous.as_ref().map(Arc::as_ptr) == field.map(Arc::as_ptr)
            }) {
                *end = index + 1;
            } else {
                groups.push((index + 1, field.cloned()));
            }
        }
        DeformationState {
            groups,
            lattice_scale: 1,
        }
    }

    /// Install a stroke preview or an undo snapshot. A map wraps each
    /// existing operand once. New CSG operands start in world coordinates.
    /// Returns false when the snapshot no longer covers the operand list.
    pub fn set_deformation(&mut self, state: DeformationState) -> bool {
        let len = self.base_list.len() + self.edits.len();
        if state.groups.last().map_or(0, |g| g.0) != len {
            return false;
        }
        let current = self.deformation();
        let identity = DeformField::default();
        let mut before = current.groups.iter().peekable();
        let mut start = 0;
        for (end, field) in &state.groups {
            while start < *end {
                let (old_end, old) = before.peek().expect("state spans the composed list");
                let stop = (*old_end).min(*end);
                if old.as_ref().map(Arc::as_ptr) != field.as_ref().map(Arc::as_ptr) {
                    let regions = old
                        .as_deref()
                        .unwrap_or(&identity)
                        .changed_regions(field.as_deref().unwrap_or(&identity));
                    for region in regions {
                        if self
                            .pending
                            .iter()
                            .any(|c| c.kind == ChangeKind::Deform && c.new_aabb == Some(region))
                        {
                            continue;
                        }
                        self.pending.push(EditChange {
                            kind: ChangeKind::Deform,
                            handle: 0,
                            position: 0,
                            op: EditOp::Union,
                            old_op: None,
                            old_aabb: None,
                            new_aabb: Some(region),
                            last: false,
                            material_changed: false,
                        });
                    }
                    for pos in start..stop {
                        if pos < self.base_list.len() {
                            let node =
                                mapped_node(&self.base_list.edits()[pos].node, field.as_ref());
                            self.base_list.replace_node(pos, node);
                        } else {
                            let edit = &mut self.edits[pos - self.base_list.len()];
                            edit.node = mapped_node(&edit.node, field.as_ref());
                        }
                    }
                }
                start = stop;
                if stop == *old_end {
                    before.next();
                }
            }
        }
        self.base = self.base_list.to_node();
        self.index_topology_dirty = true;
        true
    }

    pub fn handles(&self) -> impl Iterator<Item = EditHandle> + '_ {
        self.edits.iter().map(|edit| edit.handle)
    }

    /// Authored suffix as owned copies, in fold order.
    pub fn authored(&self) -> Vec<(EditHandle, EditOp, Node)> {
        self.edits
            .iter()
            .map(|edit| (edit.handle, edit.op, edit.node.clone()))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.edits.len()
    }

    /// Number of the last frozen revision.
    pub fn number(&self) -> u64 {
        self.number
    }

    /// User undo entries. Simulation replacements do not add entries.
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    pub fn is_empty(&self) -> bool {
        self.edits.is_empty()
    }

    /// Operator and node of an authored handle.
    pub fn edit(&self, handle: EditHandle) -> Option<(EditOp, &Node)> {
        self.edits
            .iter()
            .find(|edit| edit.handle == handle)
            .map(|edit| (edit.op, &edit.node))
    }

    /// True when a change to `handle` is the last one the fold applies.
    pub fn is_last(&self, handle: EditHandle) -> bool {
        self.edits.last().is_some_and(|edit| edit.handle == handle)
    }

    /// Dense edit position of a handle in the composed list.
    fn dense_position(&self, index: usize) -> usize {
        self.base_list.len() + index
    }

    fn note_replace(&mut self, index: usize) {
        let position = self.dense_position(index);
        if !self.dirty_positions.contains(&position) {
            self.dirty_positions.push(position);
        }
    }

    /// Replace the authored suffix with `edits`, in fold order.
    ///
    /// This is the viewer's reset path: it restores the state saved before an
    /// animation installed its movers. Undo history and pending changes are
    /// discarded, and the index is rebuilt on the next freeze.
    /// Returns false without changing the session for duplicate, zero, or
    /// exhausted handles.
    pub fn set_authored(
        &mut self,
        edits: impl IntoIterator<Item = (EditHandle, EditOp, Node)>,
    ) -> bool {
        let edits: Vec<_> = edits
            .into_iter()
            .map(|(handle, op, node)| AuthoredEdit {
                handle,
                op,
                node,
                material: None,
            })
            .collect();
        if !valid_handles(edits.iter().map(|edit| edit.handle)) {
            return false;
        }
        self.edits = edits;
        self.history.clear();
        self.pending.clear();
        let highest = self.edits.iter().map(|edit| edit.handle).max().unwrap_or(0);
        self.next_handle = self.next_handle.max(highest + 1);
        self.dirty_positions.clear();
        self.index_topology_dirty = true;
        true
    }

    /// Rebuild the authored suffix from a published revision.
    ///
    /// Work that arrives while a revision is baking can be canceled back to the
    /// published state. Restoring this way makes the next freeze compute a
    /// published-to-latest difference instead of the difference between two
    /// input events, which would silently drop a rejected target. Returns false
    /// when the revision's base is not this session's base.
    pub fn restore_from_revision(&mut self, revision: &SceneRevision) -> bool {
        if !revision.matches_base(&self.base_list) {
            // A canceled deformation may have replaced maps on generated
            // operands. Verify the underlying authored base before restoring.
            if revision.base_len != self.base_list.len() || revision.list.len() < revision.base_len
            {
                return false;
            }
            let mut restored = self.base_list.clone();
            for (i, published) in revision.list.edits()[..revision.base_len]
                .iter()
                .enumerate()
            {
                let (node, field) = split_map(&published.node);
                if node != split_map(&restored.edits()[i].node).0 {
                    return false;
                }
                restored.replace_node(i, mapped_node(node, field));
            }
            if !revision.matches_base(&restored) {
                return false;
            }
            self.base = restored.to_node();
            self.base_list = restored;
        }
        self.edits = revision.list.edits()[revision.base_len..]
            .iter()
            .zip(&revision.authored)
            .map(|(edit, handle)| AuthoredEdit {
                handle: *handle,
                op: edit.op,
                node: edit.node.clone(),
                material: edit.material,
            })
            .collect();
        self.materials = revision.list.materials().to_vec();
        self.history.clear();
        self.pending.clear();
        self.number = revision.number;
        self.generation = self.generation.max(revision.number);
        self.next_handle = self
            .edits
            .iter()
            .map(|edit| edit.handle)
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .expect("validated handles")
            .max(self.next_handle);
        self.index = EditIndex::build(&revision.list);
        self.dirty_positions.clear();
        self.index_topology_dirty = false;
        true
    }

    /// Append an edit and return its stable handle.
    pub fn add(&mut self, op: EditOp, node: Node) -> EditHandle {
        self.add_with_material(op, node, None)
    }

    /// Append an edit carrying an optional palette material.
    pub fn add_with_material(
        &mut self,
        op: EditOp,
        node: Node,
        material: Option<MaterialId>,
    ) -> EditHandle {
        let handle = self.next_handle;
        self.next_handle = self
            .next_handle
            .checked_add(1)
            .expect("edit handles exhausted");
        let aabb = influence(op, &node);
        let position = self.edits.len();
        self.edits.push(AuthoredEdit {
            handle,
            op,
            node,
            material,
        });
        self.index_topology_dirty = true;
        self.history.push(UndoAction::Remove(handle));
        self.record(EditChange {
            kind: ChangeKind::Add,
            handle,
            position,
            op,
            old_op: None,
            old_aabb: None,
            new_aabb: Some(aabb),
            last: true,
            material_changed: false,
        });
        handle
    }

    /// Add an immutable material to the session palette, deduplicating equal
    /// entries. The id stays valid across revisions because the palette is
    /// cloned into every composed list.
    pub fn add_material(&mut self, material: Material) -> Result<MaterialId, MaterialError> {
        material.validate()?;
        if let Some(id) = self.materials.iter().position(|entry| *entry == material) {
            return Ok(id as MaterialId);
        }
        if self.materials.len() >= MAX_MATERIALS {
            return Err(MaterialError::Full);
        }
        let id = self.materials.len() as MaterialId;
        self.materials.push(material);
        Ok(id)
    }

    pub fn materials(&self) -> &[Material] {
        &self.materials
    }

    /// Material of one authored handle, if it has one.
    pub fn edit_material(&self, handle: EditHandle) -> Option<Option<MaterialId>> {
        self.edits
            .iter()
            .find(|edit| edit.handle == handle)
            .map(|edit| edit.material)
    }

    /// Remove a handle. Its former fold position is ignored: the fold is a
    /// sequence, so dropping one edit applies the rest in their original order.
    pub fn remove(&mut self, handle: EditHandle) -> bool {
        let Some(index) = self.edits.iter().position(|edit| edit.handle == handle) else {
            return false;
        };
        let edit = self.edits.remove(index);
        self.index_topology_dirty = true;
        self.history.push(UndoAction::Reinsert {
            index,
            edit: AuthoredEdit {
                handle,
                op: edit.op,
                node: edit.node.clone(),
                material: edit.material,
            },
        });
        self.record(EditChange {
            kind: ChangeKind::Remove,
            handle,
            position: index,
            op: edit.op,
            old_op: Some(edit.op),
            old_aabb: Some(influence(edit.op, &edit.node)),
            new_aabb: None,
            last: index == self.edits.len(),
            material_changed: false,
        });
        true
    }

    /// Replace an edit's operator and node in place, keeping its fold position.
    /// Moving an edit is a replace with a translated node.
    pub fn replace(&mut self, handle: EditHandle, op: EditOp, node: Node) -> bool {
        self.replace_internal(handle, op, node, true)
    }

    /// Apply a simulation pose without adding to the user's undo history.
    /// Identical poses return false and do not create a pending revision.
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
        let Some(index) = self.edits.iter().position(|edit| edit.handle == handle) else {
            return false;
        };
        if self.edits[index].op == op && self.edits[index].node == node {
            return false;
        }
        let old_op = self.edits[index].op;
        let old_node = self.edits[index].node.clone();
        let old_aabb = influence(old_op, &old_node);
        let material = self.edits[index].material;
        if record_undo {
            self.history.push(UndoAction::Restore {
                handle,
                op: old_op,
                node: old_node,
                material,
            });
        }
        self.edits[index].op = op;
        self.edits[index].node = node.clone();
        self.note_replace(index);
        self.record(EditChange {
            kind: ChangeKind::Replace,
            handle,
            position: index,
            op,
            old_op: Some(old_op),
            old_aabb: Some(old_aabb),
            new_aabb: Some(influence(op, &node)),
            last: index + 1 == self.edits.len(),
            material_changed: false,
        });
        true
    }

    /// Change only an edit's material. This is a replace change marked
    /// `material_changed`, so planning takes the conservative path instead of
    /// reusing bricks whose material data is now stale.
    pub fn replace_material(&mut self, handle: EditHandle, material: Option<MaterialId>) -> bool {
        let Some(index) = self.edits.iter().position(|edit| edit.handle == handle) else {
            return false;
        };
        if self.edits[index].material == material {
            return false;
        }
        let old = self.edits[index].material;
        let old_op = self.edits[index].op;
        let old_node = self.edits[index].node.clone();
        let old_aabb = influence(old_op, &old_node);
        self.history.push(UndoAction::Restore {
            handle,
            op: old_op,
            node: old_node,
            material: old,
        });
        self.edits[index].material = material;
        self.note_replace(index);
        self.record(EditChange {
            kind: ChangeKind::Replace,
            handle,
            position: index,
            op: old_op,
            old_op: Some(old_op),
            old_aabb: Some(old_aabb),
            new_aabb: Some(old_aabb),
            last: index + 1 == self.edits.len(),
            material_changed: true,
        });
        true
    }

    /// Translate an edit's whole subtree. Convenience over [`Self::replace`].
    pub fn translate(&mut self, handle: EditHandle, by: crate::math::Vec3) -> bool {
        let Some((op, node)) = self.edit(handle) else {
            return false;
        };
        let node = Node::translate(by, node.clone());
        self.replace(handle, op, node)
    }

    /// Undo the most recent command by applying its inverse.
    pub fn undo(&mut self) -> bool {
        let Some(action) = self.history.pop() else {
            return false;
        };
        match action {
            UndoAction::Remove(handle) => {
                self.remove_internal(handle, false);
            }
            UndoAction::Reinsert { index, edit } => {
                let handle = edit.handle;
                let op = edit.op;
                let node = edit.node.clone();
                self.edits.insert(index, edit);
                self.index_topology_dirty = true;
                self.record(EditChange {
                    kind: ChangeKind::Add,
                    handle,
                    position: index,
                    op,
                    old_op: None,
                    old_aabb: None,
                    new_aabb: Some(influence(op, &node)),
                    last: index + 1 == self.edits.len(),
                    material_changed: false,
                });
            }
            UndoAction::Restore {
                handle,
                op,
                node,
                material,
            } => {
                let Some(index) = self.edits.iter().position(|edit| edit.handle == handle) else {
                    return false;
                };
                let current = influence(self.edits[index].op, &self.edits[index].node);
                let material_changed = self.edits[index].material != material;
                self.edits[index].op = op;
                self.edits[index].node = node.clone();
                self.edits[index].material = material;
                self.note_replace(index);
                self.record(EditChange {
                    kind: ChangeKind::Replace,
                    handle,
                    position: index,
                    op,
                    old_op: None,
                    old_aabb: Some(current),
                    new_aabb: Some(influence(op, &node)),
                    last: index + 1 == self.edits.len(),
                    material_changed,
                });
            }
        }
        true
    }

    fn remove_internal(&mut self, handle: EditHandle, record_undo: bool) -> bool {
        let Some(index) = self.edits.iter().position(|edit| edit.handle == handle) else {
            return false;
        };
        let edit = self.edits.remove(index);
        self.index_topology_dirty = true;
        if record_undo {
            self.history.push(UndoAction::Reinsert {
                index,
                edit: AuthoredEdit {
                    handle,
                    op: edit.op,
                    node: edit.node.clone(),
                    material: edit.material,
                },
            });
        }
        self.record(EditChange {
            kind: ChangeKind::Remove,
            handle,
            position: index,
            op: edit.op,
            old_op: Some(edit.op),
            old_aabb: Some(influence(edit.op, &edit.node)),
            new_aabb: None,
            last: index == self.edits.len(),
            material_changed: false,
        });
        true
    }

    /// Merge a change for the same handle, so a dragged brush produces one
    /// old-to-final box instead of the space between every intermediate pose.
    fn record(&mut self, change: EditChange) {
        let Some(index) = self
            .pending
            .iter()
            .position(|pending| pending.handle == change.handle)
        else {
            self.pending.push(change);
            return;
        };
        let existing = self.pending[index];
        if existing.kind == ChangeKind::Add && change.kind == ChangeKind::Remove {
            // The edit never published; there is no net field change.
            self.pending.remove(index);
            return;
        }
        self.pending[index] = EditChange {
            kind: if existing.kind == ChangeKind::Add {
                ChangeKind::Add
            } else if change.kind == ChangeKind::Remove {
                ChangeKind::Remove
            } else {
                ChangeKind::Replace
            },
            handle: change.handle,
            position: change.position,
            op: change.op,
            old_op: existing.old_op.or(change.old_op),
            old_aabb: existing.old_aabb.or(change.old_aabb),
            new_aabb: change.new_aabb,
            last: change.last,
            material_changed: existing.material_changed || change.material_changed,
        };
    }

    /// Freeze the current state into a revision and start a new change batch.
    ///
    /// The base list is cloned and the authored suffix appended in order, so
    /// base edit ids and their packed tapes stay stable across revisions.
    /// Replacements refit the cached [`EditIndex`] in place; adds, removes, and
    /// undo reordering rebuild it, because the spatial partition would no longer
    /// cover the list.
    pub fn freeze(&mut self) -> RevisionRef {
        let list = self.composed_list();
        let mut prep = RevisionPrep {
            edits: list.len(),
            ..RevisionPrep::default()
        };
        if self.index_topology_dirty
            || self.index.len() != list.len()
            || self.index.should_rebuild()
        {
            self.index = EditIndex::build(&list);
            self.dirty_positions.clear();
            self.index_topology_dirty = false;
            prep.index_rebuilt = true;
        } else {
            let positions = std::mem::take(&mut self.dirty_positions);
            let refit = self.index.refit(&list, &positions);
            prep.index_refit_edits = refit.edited;
        }
        let changes = std::mem::take(&mut self.pending);
        let authored: Vec<EditHandle> = self.edits.iter().map(|edit| edit.handle).collect();
        let index = self.index.clone();
        self.generation = self
            .generation
            .checked_add(1)
            .expect("revision generations exhausted");
        self.number = self.generation;
        Arc::new(SceneRevision::assemble(
            self.number,
            list,
            index,
            self.base_list.len(),
            changes,
            authored,
            prep,
        ))
    }

    /// Freeze only if a command is waiting; returns `None` otherwise.
    pub fn freeze_if_changed(&mut self) -> Option<RevisionRef> {
        if self.pending.is_empty() {
            None
        } else {
            Some(self.freeze())
        }
    }

    /// The composed authoring graph, for static backends and validation.
    pub fn scene(&self) -> Node {
        let mut list = self.base_list.clone();
        list.set_materials(self.materials.clone());
        for edit in &self.edits {
            list.push_with_material(edit.op, edit.node.clone(), edit.material);
        }
        list.to_node()
    }
}

/// Blend-expanded world influence of one edit, matching [`crate::edit::Edit`].
pub fn influence(op: EditOp, node: &Node) -> Aabb {
    node.aabb().expand(op.blend())
}

/// Operator and node of one handle in a frozen revision's authored suffix.
pub(crate) fn authored_node(
    revision: &SceneRevision,
    handle: EditHandle,
) -> Option<(EditOp, &Node)> {
    revision
        .authored
        .iter()
        .position(|authored| *authored == handle)
        .and_then(|index| revision.list.edits().get(revision.base_len + index))
        .map(|edit| (edit.op, &edit.node))
}

/// A difference is max(a, -b), so a alone is a lower bound. Keep that
/// bound through monotone operators to avoid evaluating every repeated
/// perforation on every neighboring brick. Stop at non-monotone operators.
fn generated_lower_bound(node: &Node) -> Node {
    match node {
        Node::Difference { a, .. } | Node::SmoothDifference { a, .. } => generated_lower_bound(a),
        Node::Transform { transform, child } => {
            Node::transform(*transform, generated_lower_bound(child))
        }
        Node::Union(children) => Node::union(children.iter().map(generated_lower_bound)),
        _ => node.clone(),
    }
}

/// Old and new operator/node pairs for the changed edits.
///
/// The interval proof evaluates these nodes directly over a brick, which is far
/// tighter than a distance to the edit's world AABB for a thin rotated shape
/// (a cutter capsule's AABB is many times its own volume). A replacement
/// contributes both nodes: leaving the old region and entering the new one are
/// separate reasons a stored brick can change.
pub fn proof_edits_for(
    published: Option<&SceneRevision>,
    target: &SceneRevision,
    changes: &[EditChange],
) -> Vec<(EditOp, Node)> {
    if changes
        .iter()
        .any(|change| change.kind == ChangeKind::Deform)
    {
        // The inverse map is exactly identity outside the dirty boxes.
        // Inside, even a previously empty brick can gain a surface.
        return Vec::new();
    }
    let mut edits = Vec::with_capacity(changes.len() * 2);
    for change in changes {
        if change.kind == ChangeKind::Base {
            // Generated roots have stable positions, not authored handles.
            // Either pose can affect stored distances beyond its zero set.
            for revision in published.into_iter().chain([target]) {
                if let Some(edit) = revision.list.edits().get(change.position) {
                    edits.push((edit.op, generated_lower_bound(&edit.node)));
                }
            }
            continue;
        }
        if let Some((op, node)) = authored_node(target, change.handle) {
            edits.push((op, node.clone()));
        }
        if let Some(published) = published {
            if let Some((op, node)) = authored_node(published, change.handle) {
                edits.push((op, node.clone()));
            }
        }
    }
    edits
}

/// Published state of one brick under the edit proof.
#[derive(Clone, Copy)]
pub(crate) enum PublishedBounds {
    /// The published field has no surface in this brick. It may be uniformly
    /// empty or uniformly solid, and in both cases the base field it hides may
    /// contain a surface that removing an edit would expose.
    SurfaceFree,
    /// Conservative bounds of the published field over the brick.
    Known(f64, f64),
    /// A resident brick with no recorded interval. It cannot be proven.
    Unknown,
}

/// Reusable inputs for testing a changed node against published cells.
pub(crate) struct EditProof<'a> {
    op: EditOp,
    node: &'a Node,
    distance_bound: Option<Aabb>,
}

impl<'a> EditProof<'a> {
    pub(crate) fn new(op: EditOp, node: &'a Node) -> Self {
        Self {
            op,
            node,
            distance_bound: node
                .has_aabb_distance_bound()
                .then(|| node.aabb())
                .filter(|bounds| bounds.is_finite() && !bounds.is_empty()),
        }
    }

    /// Fold this edit's field interval into a published brick interval.
    ///
    /// Used when a brick is reused without baking: the samples stay, but the
    /// stored bounds must describe the new field so later edits can still use
    /// them. The result is a conservative enclosure of the changed field.
    pub(crate) fn fold_bounds(&self, published: (f64, f64), world: &Aabb) -> (f64, f64) {
        let interval = self.node.interval(world);
        let (a, b) = (published.0, published.1);
        let k = self.op.blend();
        match self.op {
            EditOp::Union | EditOp::SmoothUnion { .. } => {
                (a.min(interval.lo) - k * 0.25, b.min(interval.hi))
            }
            EditOp::Subtract | EditOp::SmoothSubtract { .. } => {
                (a.max(-interval.hi), b.max(-interval.lo) + k * 0.25)
            }
            EditOp::Intersect | EditOp::SmoothIntersect { .. } => {
                (a.max(interval.lo), b.max(interval.hi) + k * 0.25)
            }
        }
    }

    /// True when the changed edit cannot alter this brick's rendered result.
    ///
    /// When exact per-brick sample bounds are available, the sign and value
    /// tests below use those stored-sample extrema. Otherwise they fall back to
    /// the continuous field bounds. Two proofs are used:
    ///
    /// - **Surface-free bricks only need their sign preserved.** A positive,
    ///   surface-free brick contains no zero crossing; a union that stays
    ///   positive (or a subtract of a negative brick by a positive cutter)
    ///   cannot create one. The stored distance magnitude may go stale, but the
    ///   tracer clamps every step to the current brick's exit and enters every
    ///   brick along the ray, so a stale positive step hint cannot skip a
    ///   surface that lives in another brick. The stored bounds are still
    ///   updated by folding the edit interval ([`Self::fold_bounds`]), so later
    ///   edits keep a conservative enclosure. This is what keeps an added
    ///   sphere local instead of re-baking the huge cone where `min(terrain,
    ///   sphere)` changes a value but not the surface.
    /// - **Bricks that straddle zero keep the value proof.** They are the only
    ///   ones whose stored samples feed the hit surface, so the edit must be
    ///   inert at the brick's published extreme.
    ///
    /// With sample extrema, "stored brick" means the values actually baked in
    /// the atlas; the continuous field enclosure remains the conservative
    /// fallback used by static-page and occupancy paths.
    pub(crate) fn leaves_unchanged(&self, world: &Aabb, published: PublishedBounds) -> bool {
        self.leaves_unchanged_with_samples(world, published, None)
    }

    /// Like [`Self::leaves_unchanged`], but when the exact extrema of the
    /// stored samples are known it uses them for both the sign shortcuts and
    /// the value-preservation limit on union/subtract. The continuous field
    /// bounds are still used for intersections and remain the fallback. The
    /// tighter limits are valid for the rendered samples: if a union's edit
    /// field is above the old sample maximum plus the blend margin everywhere
    /// in the test box, it cannot change any stored sample; a subtraction is
    /// symmetric with the sample minimum. A brick whose stored samples are all
    /// safely one side of zero can keep its sign under the corresponding
    /// operation without comparing magnitudes.
    pub(crate) fn leaves_unchanged_with_samples(
        &self,
        world: &Aabb,
        published: PublishedBounds,
        samples: Option<(f64, f64)>,
    ) -> bool {
        let margin = self.op.blend();
        let limit = match published {
            PublishedBounds::SurfaceFree => 0.0,
            PublishedBounds::Unknown => return false,
            PublishedBounds::Known(lo, hi) => match self.op {
                EditOp::Union | EditOp::SmoothUnion { .. } => {
                    samples.map_or(hi, |(_, sample_hi)| sample_hi)
                }
                EditOp::Subtract | EditOp::SmoothSubtract { .. } => {
                    -samples.map_or(lo, |(sample_lo, _)| sample_lo)
                }
                EditOp::Intersect | EditOp::SmoothIntersect { .. } => hi,
            },
        } + margin;
        // A certified box distance provides a lower field bound strictly
        // outside the box. Check it before evaluating the node interval: far
        // blocks are the common case, and the interval is the expensive part.
        if let Some(bounds) = self.distance_bound {
            let distance = world.distance_to(&bounds);
            if distance > 0.0 && distance > limit {
                return true;
            }
        }
        let edit_lo = self.node.interval(world).lo;
        if let PublishedBounds::Known(lo, hi) = published {
            // The sample extremes are exact for the stored brick. Use them for
            // the sign shortcuts on union/subtract, where the rendered result
            // and the existing sign-only contract depend on the baked samples.
            let (sign_lo, sign_hi) = match (samples, self.op) {
                (Some((sample_lo, sample_hi)), EditOp::Union | EditOp::SmoothUnion { .. })
                | (
                    Some((sample_lo, sample_hi)),
                    EditOp::Subtract | EditOp::SmoothSubtract { .. },
                ) => (sample_lo, sample_hi),
                _ => (lo, hi),
            };
            let all_positive = sign_lo > margin;
            let all_negative = sign_hi < -margin;
            match self.op {
                EditOp::Union | EditOp::SmoothUnion { .. } => {
                    // min(negative, anything) stays negative.
                    if all_negative {
                        return true;
                    }
                    // Both sides are positive and at least a blend away from
                    // zero, so smooth_min stays positive.
                    if all_positive && edit_lo > margin {
                        return true;
                    }
                }
                EditOp::Subtract | EditOp::SmoothSubtract { .. } => {
                    // max(positive, -anything) stays positive.
                    if all_positive {
                        return true;
                    }
                    // Both max operands are negative: the cutter is positive
                    // here, so -edit is negative and smooth_max stays negative.
                    if all_negative && edit_lo > margin {
                        return true;
                    }
                }
                EditOp::Intersect | EditOp::SmoothIntersect { .. } => {}
            }
        }

        edit_lo > limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;

    fn sphere(at: Vec3, r: f64) -> Node {
        Node::translate(at, Node::sphere(r))
    }

    #[test]
    fn dominance_accounts_for_smooth_blends_beyond_hard_contact() {
        let node = Node::sphere(1.0);
        let sample = Vec3::new(1.25, 0.0, 0.0);
        let world = Aabb::new(sample, sample);
        for (op, hard, bounds) in [
            (
                EditOp::SmoothUnion { k: 0.5 },
                EditOp::Union,
                PublishedBounds::Known(0.0, 0.1),
            ),
            (
                EditOp::SmoothSubtract { k: 0.5 },
                EditOp::Subtract,
                PublishedBounds::Known(-0.1, 0.0),
            ),
        ] {
            assert!(EditProof::new(hard, &node).leaves_unchanged(&world, bounds));
            let proof = EditProof::new(op, &node);
            assert!(!proof.leaves_unchanged(&world, bounds));
            assert!(!proof.leaves_unchanged(&world, PublishedBounds::SurfaceFree));
            let far = Vec3::new(2.0, 0.0, 0.0);
            assert!(proof.leaves_unchanged(&Aabb::new(far, far), bounds));
        }
    }

    #[test]
    fn a_far_union_reuses_surface_free_bricks_but_not_a_surface() {
        let far_node = sphere(Vec3::new(100.0, 0.0, 0.0), 0.5);
        let far = EditProof::new(EditOp::Union, &far_node);
        let world = Aabb::from_center_half(Vec3::ZERO, Vec3::splat(0.1));
        // A positive or negative surface-free brick keeps its sign.
        assert!(far.leaves_unchanged(&world, PublishedBounds::Known(10.0, 30.0)));
        assert!(far.leaves_unchanged(&world, PublishedBounds::Known(-30.0, -10.0)));
        // A brick that contains a surface still needs the value proof.
        assert!(far.leaves_unchanged(&world, PublishedBounds::Known(-1.0, 1.0)));
        let near_node = sphere(Vec3::new(0.3, 0.0, 0.0), 0.5);
        let near = EditProof::new(EditOp::Union, &near_node);
        assert!(!near.leaves_unchanged(&world, PublishedBounds::Known(-1.0, 1.0)));
    }

    #[test]
    fn sample_extrema_tighten_union_and_subtract_value_proofs() {
        let node = sphere(Vec3::new(1.2, 0.0, 0.0), 0.5);
        let world = Aabb::from_center_half(Vec3::ZERO, Vec3::splat(0.1));
        let union = EditProof::new(EditOp::Union, &node);
        let continuous = PublishedBounds::Known(-1.0, 0.9);
        assert!(!union.leaves_unchanged(&world, continuous));
        assert!(union.leaves_unchanged_with_samples(&world, continuous, Some((0.0, 0.3))));

        let subtract = EditProof::new(EditOp::Subtract, &node);
        let continuous = PublishedBounds::Known(-0.8, 0.9);
        assert!(!subtract.leaves_unchanged(&world, continuous));
        assert!(subtract.leaves_unchanged_with_samples(&world, continuous, Some((0.1, 0.4))));

        // Intersections retain the continuous upper-bound value proof.
        let intersect = EditProof::new(EditOp::Intersect, &node);
        assert!(!intersect.leaves_unchanged_with_samples(&world, continuous, Some((0.0, 0.3))));
    }

    #[test]
    fn sample_sign_shortcuts_preserve_surface_free_bricks() {
        let world = Aabb::from_center_half(Vec3::ZERO, Vec3::splat(0.1));
        let continuous = PublishedBounds::Known(-1.0, 1.0);
        let nearby = sphere(Vec3::new(1.2, 0.0, 0.0), 0.5);
        let union = EditProof::new(EditOp::Union, &nearby);
        // The value proof would compare against 0.9; the exact samples are
        // safely positive and the edit is outside the blend margin.
        assert!(!union.leaves_unchanged(&world, continuous));
        assert!(union.leaves_unchanged_with_samples(&world, continuous, Some((0.2, 0.9))));
        // The smooth blend margin can make the same samples insufficient.
        let smooth_union = EditProof::new(EditOp::SmoothUnion { k: 0.5 }, &nearby);
        assert!(smooth_union.leaves_unchanged_with_samples(&world, continuous, Some((0.6, 0.9))));
        assert!(!smooth_union.leaves_unchanged_with_samples(&world, continuous, Some((0.2, 0.9))));
        // All-negative stored bricks keep their sign under a union even when
        // the edit overlaps them.
        let overlapping = sphere(Vec3::new(0.2, 0.0, 0.0), 0.5);
        let union = EditProof::new(EditOp::Union, &overlapping);
        assert!(union.leaves_unchanged_with_samples(&world, continuous, Some((-0.9, -0.2))));
        // Intersections never take a sign shortcut.
        let intersect = EditProof::new(EditOp::Intersect, &nearby);
        assert!(!intersect.leaves_unchanged_with_samples(&world, continuous, Some((0.2, 0.9))));
    }

    #[test]
    fn folded_bounds_stay_conservative_for_reused_bricks() {
        let world = Aabb::from_center_half(Vec3::ZERO, Vec3::splat(0.1));
        let union_node = sphere(Vec3::new(20.0, 0.0, 0.0), 0.5);
        let union = EditProof::new(EditOp::Union, &union_node);
        let (lo, hi) = union.fold_bounds((10.0, 30.0), &world);
        assert!(lo <= 10.0 && hi <= 30.0, "union folded to [{lo}, {hi}]");
        let (lo, hi) = union.fold_bounds((-30.0, -10.0), &world);
        assert!(lo <= -30.0 && hi <= -10.0, "union folded to [{lo}, {hi}]");
        let cutter_node = sphere(Vec3::new(20.0, 0.0, 0.0), 0.5);
        let cutter = EditProof::new(EditOp::Subtract, &cutter_node);
        let (lo, hi) = cutter.fold_bounds((10.0, 30.0), &world);
        assert!(lo >= 10.0 && hi >= 30.0, "subtract folded to [{lo}, {hi}]");
    }

    #[test]
    fn appended_edits_keep_base_ids_and_fold_order() {
        let base = sphere(Vec3::ZERO, 1.0);
        let mut session = EditSession::new(base.clone()).expect("session");
        let add = session.add(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.5));
        let cut = session.add(EditOp::Subtract, sphere(Vec3::new(2.0, 0.0, 0.0), 0.2));
        let revision = session.freeze();
        assert_eq!(revision.base_len, 1);
        assert_eq!(revision.list.len(), 3);
        assert_eq!(revision.changes.len(), 2);
        assert_eq!(revision.scope, RevisionScope::Batch);
        assert_eq!(revision.changes[0].handle, add);
        assert_eq!(revision.changes[1].handle, cut);
        assert_eq!(revision.list.edits()[1].op, EditOp::Union);
        assert_eq!(revision.list.edits()[2].op, EditOp::Subtract);
        // The base edit is unchanged, so its id and bounds survive.
        assert_eq!(
            revision.list.edits()[0].aabb,
            EditList::from_node(&base).unwrap().edits()[0].aabb
        );
    }

    #[test]
    fn a_single_trailing_change_is_local() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handle = session.add(EditOp::Union, sphere(Vec3::new(4.0, 0.0, 0.0), 0.5));
        session.freeze();
        session.replace(handle, EditOp::Union, sphere(Vec3::new(5.0, 0.0, 0.0), 0.5));
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Local);
        assert_eq!(revision.changes.len(), 1);
        let change = revision.changes[0];
        assert_eq!(change.kind, ChangeKind::Replace);
        assert_eq!(change.old_aabb.unwrap().center().x, 4.0);
        assert_eq!(change.new_aabb.unwrap().center().x, 5.0);
    }

    #[test]
    fn dragging_one_handle_coalesces_to_old_and_final_boxes() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handle = session.add(EditOp::Union, sphere(Vec3::new(3.0, 0.0, 0.0), 0.5));
        session.freeze();
        for x in [4.0, 5.0, 6.0] {
            session.replace(handle, EditOp::Union, sphere(Vec3::new(x, 0.0, 0.0), 0.5));
        }
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Local);
        assert_eq!(revision.changes.len(), 1);
        let change = revision.changes[0];
        assert_eq!(change.old_aabb.unwrap().center().x, 3.0);
        assert_eq!(change.new_aabb.unwrap().center().x, 6.0);
    }

    #[test]
    fn removing_the_last_edit_is_local_and_undo_restores_it() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handle = session.add(EditOp::Subtract, sphere(Vec3::new(2.0, 0.0, 0.0), 0.5));
        session.freeze();
        assert!(session.remove(handle));
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Local);
        assert_eq!(revision.changes[0].kind, ChangeKind::Remove);
        assert_eq!(revision.list.len(), 1);
        assert!(session.undo());
        let revision = session.freeze();
        assert_eq!(revision.list.len(), 2);
        assert_eq!(revision.list.edits()[1].op, EditOp::Subtract);
        assert_eq!(revision.scope, RevisionScope::Local);
        assert_eq!(revision.changes[0].kind, ChangeKind::Add);
    }

    #[test]
    fn an_earlier_union_change_among_later_unions_is_a_batch() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let first = session.add(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.4));
        session.add(EditOp::Union, sphere(Vec3::new(-2.0, 0.0, 0.0), 0.4));
        session.freeze();
        session.replace(first, EditOp::Union, sphere(Vec3::new(2.5, 0.0, 0.0), 0.4));
        let revision = session.freeze();
        // The later edit is a union too, so the min fold's dominance proof
        // covers the non-trailing change.
        assert_eq!(revision.scope, RevisionScope::Batch);
        assert!(!revision.changes[0].last);
    }

    #[test]
    fn an_earlier_union_change_before_a_subtraction_is_conservative() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let first = session.add(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.4));
        session.add(EditOp::Subtract, sphere(Vec3::new(-2.0, 0.0, 0.0), 0.4));
        session.freeze();
        session.replace(first, EditOp::Union, sphere(Vec3::new(2.5, 0.0, 0.0), 0.4));
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Conservative);
    }

    #[test]
    fn appended_smooth_batch_is_local_batch_not_conservative() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        for step in 0..2 {
            session.add(
                EditOp::SmoothUnion { k: 0.5 },
                sphere(Vec3::new(step as f64 + 2.0, 0.0, 0.0), 0.3),
            );
        }
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Batch);
        assert_eq!(revision.changes.len(), 2);
    }

    #[test]
    fn a_homogeneous_batch_removal_is_local() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handles: Vec<_> = (0..4)
            .map(|step| {
                session.add(
                    EditOp::Union,
                    sphere(Vec3::new(step as f64 + 1.0, 0.0, 0.0), 0.3),
                )
            })
            .collect();
        session.freeze();
        for handle in handles.iter().rev() {
            assert!(session.remove(*handle));
        }
        let revision = session.freeze();
        assert_eq!(revision.scope, RevisionScope::Batch);
        assert_eq!(revision.changes.len(), 4);
    }

    #[test]
    fn operator_replacements_are_conservative() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handle = session.add(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.5));
        session.freeze();
        session.replace(
            handle,
            EditOp::SmoothUnion { k: 0.5 },
            sphere(Vec3::new(2.0, 0.0, 0.0), 0.5),
        );
        assert_eq!(session.freeze().scope, RevisionScope::Conservative);
        session.replace(handle, EditOp::Intersect, sphere(Vec3::ONE, 0.5));
        assert_eq!(session.freeze().scope, RevisionScope::Conservative);
    }

    #[test]
    fn add_then_remove_before_freeze_has_no_net_change() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        let handle = session.add(EditOp::Union, sphere(Vec3::ONE, 0.3));
        assert!(session.remove(handle));
        let revision = session.freeze();
        assert!(revision.changes.is_empty());
        assert_eq!(revision.scope, RevisionScope::Unchanged);
        assert_eq!(revision.list.len(), 1);
        // Undo still walks the command history: the removal is undone first.
        assert!(session.undo());
        assert_eq!(session.len(), 1);
        let revision = session.freeze();
        assert_eq!(revision.list.len(), 2);
    }

    #[test]
    fn a_frozen_revision_keeps_commands_that_arrive_later() {
        let mut session = EditSession::new(sphere(Vec3::ZERO, 1.0)).expect("session");
        session.add(EditOp::Union, sphere(Vec3::new(2.0, 0.0, 0.0), 0.4));
        let first = session.freeze();
        session.add(EditOp::Union, sphere(Vec3::new(-2.0, 0.0, 0.0), 0.4));
        let second = session.freeze();
        assert_eq!(first.list.len(), 2);
        assert_eq!(second.list.len(), 3);
        assert_eq!(second.number, first.number + 1);
        assert_eq!(second.changes.len(), 1);
        assert_eq!(second.changes[0].handle, 2);
    }
}
