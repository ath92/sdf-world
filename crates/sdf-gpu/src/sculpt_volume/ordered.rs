//! Cached spatial programs for a selection buried under ordered operations.
//! Each cell points to a postfix program, not a resampled distance. Static
//! operands can be removed only when they cannot matter for ANY moving pose.
//! The selected shape has a separate local grid, shared by reflected copies.
use sdf_core::{
    Aabb, DeformField, Edit, EditOp, Mat4, Node, Primitive, Vec3,
    model::{Model, OrderedExpr},
};
use std::{collections::HashMap, sync::Arc};
use wgpu::util::DeviceExt;

const SIDE: usize = 24;
const CELLS: usize = SIDE * SIDE * SIDE;
// Worker header (word offsets). 0 disables material lookup, 1 tags this
// format, 2 addresses the deformation arena, 3 reports zero reused bricks. 4/8 are the old
// footprint, 7 the reference voxel size, 11 the number of poses. 12/20 are table descriptors
// (origin, table address, inverse cell size). 28 is the selection mode,
// 32/36 and 40/44 are local footprints for normal and reduced scales.
// 48/52 bound all inverse maps. 51 is the maximum displacement of the
// model base and 55 bounds ray steps inside the combined deformation support.
// 19 flags a second local table for cells where smooth dabs widen the
// input range. 56/60 bound those dabs, 64/68 bound their local reach.
// 27 is the bounded patch side (zero for a movable selection).
// Bounded patches reuse 3/4/5 for a brickmap flag, distance clamp and
// displacement-texture flag. These programs never cross the worker boundary.
// 29 enables the local deformation support at 72/76.
// 30/31 point to reciprocal stretch bounds for the world/local cells.
const HEADER: usize = 80;
const WORLD_BAND: f64 = 0.25;
const SURFACE_BAND: f64 = 0.025;
const WIDE: u32 = 8;
const MAX_WORDS: usize = 4 * 1024 * 1024;
// Applies to a single emitted cell, after interval pruning.
const MAX_OPS: usize = 1024;
const BRUSH_BATCH_SIZE: usize = 16;
const FAR: f64 = 1e6;
// Deep chains can exhaust trace_ordered's bounded march before reaching
// the far side of a patch. Decline the entire program instead of drawing
// holes. This is a stretch budget, independent of the number of dabs.
const MAX_LOCAL_STRETCH: f64 = 8.;
pub(crate) const MAGIC: u32 = 0x53444633;
pub(super) const MODE: u32 = 5;
const INSTANCE: u32 = 6;
const NEGATE: u32 = 7;
const CONSTANT: u32 = 8;
const MAP: u32 = 9;
// A local inverse map acts on the current coordinate. MAP restores an
// absolute source before a sibling is evaluated.
const LOCAL_MAP: u32 = 15;
const BRICK: u32 = 16;
type PartGrid = (Arc<Node>, [f32; 4]);
const FIRST_PRIM: u32 = 10;
const FIRST_GRID: u32 = 20;
const STRIDE: usize = 20;

fn bits(x: f64) -> u32 {
    (x as f32).to_bits()
}
fn xyz(v: Vec3) -> [u32; 3] {
    v.to_array().map(bits)
}

// Source zero is identity. A program changes coordinates only when a
// surviving operand needs a different field, always starting from world p.
#[derive(Default)]
struct Block {
    code: Vec<u32>,
    field: usize,
    wide: bool,
    sources: Vec<Source>,
    work: Vec<Task>,
    // At an inactive batch root, jump directly to the preceding result.
    skip: Vec<Option<usize>>,
}

enum Task {
    Visit(usize, f64, f64),
    Write([u32; 2]),
}

// Consecutive dabs stay in authored order. A batch that cannot affect
// this cell's required interval costs one box test, including mirrored dabs.
struct BrushBatch {
    first: usize,
    last: usize,
    bounds: Aabb,
    widening: f64,
}

struct Mapping {
    field: Arc<DeformField>,
    address: u32,
    // Parent coordinate source, part-to-table transform and matrix record.
    local: Option<(usize, Mat4, u32)>,
}

struct Source {
    stretch: f64,
    domain: Aabb,
    parent: usize,
    instruction: Option<[u32; 2]>,
    center: Vec3,
    radius: f64,
    edge: Option<Aabb>,
}

impl Block {
    fn operand(&mut self, source: usize, code: [u32; 2]) {
        if source != self.field {
            // Leaf order can return from a warped child to an unwarped
            // sibling. Reconstruct the surviving chain from the table input.
            let mut cursor = source;
            let start = self.code.len();
            while cursor != 0 {
                let map = &self.sources[cursor];
                if let Some([op, arg]) = map.instruction {
                    self.code.extend([arg, op]);
                }
                cursor = map.parent;
            }
            if self.field != 0 && self.code[start..].last() != Some(&MAP) {
                self.code.extend([0, MAP]);
            }
            self.code[start..].reverse();
            self.field = source;
        }
        self.code.extend(code);
    }
}

struct Leaf {
    source: usize,
    node: Node,
    inverse: Mat4,
    bounds: Aabb,
    stretch: f64,
    code: [u32; 2],
}

enum Item {
    Instance(u32),
    Shape(usize),
    Op {
        left: usize,
        right: usize,
        op: EditOp,
        scales: bool,
    },
}

#[derive(Default)]
struct Tree {
    bricks: Option<PartGrid>,
    used_bricks: bool,
    surface: Option<([f32; 3], f64)>,
    texture: Option<(Arc<DeformField>, [f32; 4])>,
    items: Vec<Item>,
    leaves: Vec<Leaf>,
    fields: Vec<Mapping>,
    constants: Vec<f32>,
    source: usize,
    model_source: usize,
    model_root: Option<usize>,
    brushes: Vec<BrushBatch>,
}

impl Tree {
    fn bind(&mut self, field: Option<&Arc<DeformField>>) -> Option<()> {
        self.source = match field {
            None => 0,
            Some(field) => {
                if let Some(i) = self
                    .fields
                    .iter()
                    .position(|m| m.local.is_none() && Arc::ptr_eq(&m.field, field))
                {
                    i + 1
                } else {
                    // Check the largest allocation before copying the sparse lattice.
                    let samples = field.bricks().count() * sdf_core::DEFORM_BRICK_SIZE.pow(3) * 3;
                    if self.constants.len() + samples > MAX_WORDS {
                        return None;
                    }
                    let registers = crate::deform::pack(field, &mut self.constants).ok()?;
                    if self.constants.len() > MAX_WORDS {
                        return None;
                    }
                    self.fields.push(Mapping {
                        field: field.clone(),
                        address: registers >> 8,
                        local: None,
                    });
                    self.fields.len()
                }
            }
        };
        Some(())
    }

    fn push(&mut self, item: Item) -> usize {
        let i = self.items.len();
        self.items.push(item);
        i
    }
    fn expression(&mut self, expr: &OrderedExpr, data: &mut Vec<u32>) -> Option<usize> {
        match expr {
            OrderedExpr::Static(node, frame) => self.node(node, *frame, data),
            OrderedExpr::Instance(i) => Some(self.push(Item::Instance(*i as u32))),
            OrderedExpr::Combine {
                op,
                scale_radius,
                left,
                right,
            } => {
                let left = self.expression(left, data)?;
                let right = self.expression(right, data)?;
                Some(self.push(Item::Op {
                    left,
                    right,
                    op: *op,
                    scales: *scale_radius,
                }))
            }
        }
    }

    fn node(&mut self, node: &Node, frame: Mat4, data: &mut Vec<u32>) -> Option<usize> {
        // A structural match includes child CSG, placement and any other
        // geometry changes, but leaves outer maps and brush order intact.
        if let Some((source, grid)) = &self.bricks {
            if source.as_ref() == node {
                let start = data.len();
                let inverse = frame.inverse();
                for i in 0..3 {
                    data.extend(inverse.row(i).to_array().map(bits));
                }
                data.extend(grid.map(f32::to_bits));
                data.push(bits(super::selection::PART_BAND));
                if let Some((origin, _)) = self.surface {
                    data.extend(origin.map(f32::to_bits));
                }
                data.resize(start + STRIDE, 0);
                let index = self.leaves.len();
                self.leaves.push(Leaf {
                    source: self.source,
                    node: node.clone(),
                    inverse,
                    bounds: node.aabb().transform(&frame),
                    stretch: 1.,
                    code: [BRICK, start as u32],
                });
                self.used_bricks = true;
                return Some(self.push(Item::Shape(index)));
            }
        }
        // Fold a mirrored sphere as one hard union before applying the
        // dab's operation, including at a shifted symmetry plane. Blending
        // each copy separately would change the field where they overlap.
        if let Node::Mirror { symmetry, child } = node {
            let Node::Transform { transform, child } = child.as_ref() else {
                return None;
            };
            if !matches!(child.as_ref(), Node::Primitive(Primitive::Sphere { .. }))
                || *transform != sdf_core::Transform::from_translation(transform.translation)
                || symmetry.fold_point(transform.translation) != transform.translation
            {
                return None;
            }
            let copies = Node::union(symmetry.reflections().map(|mask| {
                Node::translate(
                    symmetry.reflect_point(transform.translation, mask),
                    *child.clone(),
                )
            }));
            return self.node(&copies, frame, data);
        }
        let (a, b, op) = match node {
            Node::Primitive(_) | Node::Repeat { .. } => {
                let (primitive, grid) = match node {
                    Node::Primitive(p) => (p, None),
                    Node::Repeat { child, cell, count } => {
                        let Node::Primitive(p) = child.as_ref() else {
                            return None;
                        };
                        // Folding preserves the distance bound for primitives
                        // symmetric across each cell face. An arbitrary
                        // capsule can be discontinuous across the boundary.
                        if matches!(p, Primitive::Capsule { .. }) {
                            return None;
                        }
                        (p, Some((*cell, *count)))
                    }
                    _ => unreachable!(),
                };
                let inverse = frame.inverse();
                let start = data.len();
                // Model transforms are isometries or ellipsoid stretches.
                // All leaves below are 1-Lipschitz in the program's space.
                for i in 0..3 {
                    let row = inverse.row(i);
                    data.extend(row.to_array().map(bits));
                }
                let kind = match *primitive {
                    Primitive::Sphere { radius } => {
                        data.push(bits(radius));
                        0
                    }
                    Primitive::Capsule { a, b, radius } => {
                        data.extend(xyz(a));
                        data.push(bits(radius));
                        data.extend(xyz(b - a));
                        data.push(bits(if a == b {
                            0.
                        } else {
                            1. / (b - a).length_squared()
                        }));
                        1
                    }
                    Primitive::RoundedBox {
                        half_extents,
                        rounding,
                    } => {
                        data.extend(xyz(half_extents - Vec3::splat(rounding)));
                        data.push(bits(rounding));
                        2
                    }
                    Primitive::Cylinder {
                        radius,
                        half_height,
                    } => {
                        data.extend([bits(radius), bits(half_height)]);
                        3
                    }
                    Primitive::Torus { major, minor } => {
                        data.extend([bits(major), bits(minor)]);
                        4
                    }
                    _ => return None,
                };
                let first = if let Some((cell, count)) = grid {
                    // The last vec4 is free on all supported grid primitives.
                    // Store pitch and the half counts (at most 127 per axis).
                    data.resize(start + 16, 0);
                    data.extend(xyz(cell));
                    let [x, y, z] = count.map(|n| n / 2);
                    data.push(x | (y << 8) | (z << 16));
                    FIRST_GRID
                } else {
                    FIRST_PRIM
                };
                data.resize(start + STRIDE, 0);
                let index = self.leaves.len();
                self.leaves.push(Leaf {
                    source: self.source,
                    node: node.clone(),
                    inverse,
                    bounds: node.aabb().transform(&frame),
                    stretch: (0..3)
                        .map(|i| frame.row(i).truncate().length())
                        .fold(1., f64::max),
                    code: [first + kind, start as u32],
                });
                return Some(self.push(Item::Shape(index)));
            }
            Node::Deform { child, field } => {
                // Model layers use analytic fields in rigid (possibly
                // reflected) frames. A transpose maps displacement back.
                let basis = Mat4::from_cols(
                    frame.x_axis,
                    frame.y_axis,
                    frame.z_axis,
                    Mat4::IDENTITY.w_axis,
                );
                if !(basis.transpose() * basis).abs_diff_eq(Mat4::IDENTITY, 1e-8)
                    || self.constants.len() + field.bricks().count() * 12288 > MAX_WORDS
                {
                    return None;
                }
                let parent = self.source;
                let start = data.len();
                let inverse = frame.inverse();
                for i in 0..3 {
                    data.extend(inverse.row(i).to_array().map(bits));
                }
                let address = if let Some((_, grid)) = self
                    .texture
                    .as_ref()
                    .filter(|(candidate, _)| Arc::ptr_eq(field, candidate))
                {
                    data.push(u32::MAX);
                    data.extend(grid.map(f32::to_bits));
                    u32::MAX
                } else {
                    let address = crate::deform::pack(field, &mut self.constants).ok()? >> 8;
                    data.push(address);
                    address
                };
                data.resize(start + STRIDE, 0);
                self.fields.push(Mapping {
                    field: field.clone(),
                    address,
                    local: Some((parent, frame, start as u32)),
                });
                self.source = self.fields.len();
                let result = self.node(child, frame, data);
                self.source = parent;
                return result;
            }
            Node::Transform { child, transform } => {
                if transform.scale.abs().min_element() < 1. - 1e-8 {
                    return None;
                }
                return self.node(child, frame * transform.to_mat4(), data);
            }
            Node::Union(children) | Node::Intersection(children) => {
                let op = if matches!(node, Node::Union(_)) {
                    EditOp::Union
                } else {
                    EditOp::Intersect
                };
                let mut left = self.node(children.first()?, frame, data)?;
                for child in &children[1..] {
                    let right = self.node(child, frame, data)?;
                    left = self.push(Item::Op {
                        left,
                        right,
                        op,
                        scales: false,
                    });
                }
                return Some(left);
            }
            Node::Difference { a, b } => (a, b, EditOp::Subtract),
            Node::SmoothUnion { a, b, k } => (a, b, EditOp::SmoothUnion { k: *k }),
            Node::SmoothDifference { a, b, k } => (a, b, EditOp::SmoothSubtract { k: *k }),
            Node::SmoothIntersection { a, b, k } => (a, b, EditOp::SmoothIntersect { k: *k }),
            _ => return None,
        };
        let left = self.node(a, frame, data)?;
        let right = self.node(b, frame, data)?;
        Some(self.push(Item::Op {
            left,
            right,
            op,
            scales: false,
        }))
    }

    // Propagate the required range back through each op. For smooth min,
    // a child above hi + k cannot influence a result <= hi. Max is dual.
    // Negating the right input of a difference swaps the interval ends.
    fn moving_range(&self, index: usize, lo: f64, hi: f64, scale: f64, positive_only: bool) -> f64 {
        let mut work = vec![(index, lo, hi)];
        let mut reach: f64 = 0.;
        while let Some((index, lo, hi)) = work.pop() {
            match self.items[index] {
                Item::Instance(_) => {
                    reach = reach.max(if positive_only { hi } else { hi.max(-lo) })
                }
                Item::Shape(_) => (),
                Item::Op {
                    left,
                    right,
                    op,
                    scales,
                } => {
                    let k = op.blend() * if scales { scale } else { 1. };
                    let (lo, hi) = if op.kind() % 3 == 0 {
                        (lo, hi + k)
                    } else {
                        (lo - k, hi)
                    };
                    work.push((left, lo, hi));
                    let (lo, hi) = if op.is_subtract() {
                        (-hi, -lo)
                    } else {
                        (lo, hi)
                    };
                    work.push((right, lo, hi));
                }
            }
        }
        reach
    }

    fn intervals(
        &self,
        items: std::ops::RangeInclusive<usize>,
        sources: &[Source],
        ranges: &mut [[f64; 2]],
    ) {
        for i in items {
            ranges[i] = match self.items[i] {
                Item::Instance(_) => [-FAR, FAR],
                Item::Shape(index) if self.leaves[index].code[0] == BRICK => [-FAR, FAR],
                Item::Shape(index) => {
                    let Leaf {
                        node,
                        inverse,
                        bounds,
                        stretch,
                        ..
                    } = &self.leaves[index];
                    let Source {
                        center,
                        radius,
                        edge,
                        ..
                    } = sources[self.leaves[index].source];
                    if let Some(cell) = edge {
                        // Boundary cells extend to infinity. A separation
                        // along any axis also separates the original shape.
                        let gap = (bounds.min - cell.max)
                            .max(cell.min - bounds.max)
                            .max_element();
                        [if gap > 0. { gap / stretch } else { -FAR }, FAR]
                    } else {
                        let d = node.eval(inverse.transform_point3(center));
                        [d - radius, d + radius]
                    }
                }
                Item::Op {
                    left,
                    right,
                    op,
                    scales,
                } => {
                    let [a, b] = ranges[left];
                    let [mut c, mut d] = ranges[right];
                    if op.is_subtract() {
                        (c, d) = (-d, -c);
                    }
                    let k = op.blend() * if scales { 2. } else { 1. };
                    if op.kind() % 3 == 0 {
                        [EditOp::SmoothUnion { k }.fold(a, c), b.min(d)]
                    } else {
                        [a.max(c), EditOp::SmoothIntersect { k }.fold(b, d)]
                    }
                }
            };
        }
    }

    fn emit(&self, i: usize, lo: f64, hi: f64, ranges: &[[f64; 2]], out: &mut Block) -> Option<()> {
        // Explicit continuations keep the Wasm stack independent of history.
        // Schedule right before left so the emitted postfix order is unchanged.
        out.work.push(Task::Visit(i, lo, hi));
        while let Some(task) = out.work.pop() {
            if out.code.len() / 2 >= MAX_OPS {
                return None;
            }
            let (mut i, lo, hi) = match task {
                Task::Write(code) => {
                    out.code.extend(code);
                    continue;
                }
                Task::Visit(i, lo, hi) => (i, lo, hi),
            };
            while let Some(previous) = out.skip[i] {
                i = previous;
            }
            let [a, b] = ranges[i];
            if a > hi || b < lo {
                out.code
                    .extend([CONSTANT, bits(if a > hi { FAR } else { -FAR })]);
                continue;
            }
            // The model occurs exactly once beneath the ordered brush suffix.
            // Only a surviving dab that needs values beyond the usual interval
            // should make this cell call the wider local program.
            if self.model_root == Some(i) {
                out.wide = lo < -WORLD_BAND || hi > WORLD_BAND;
            }
            match self.items[i] {
                Item::Instance(index) => out.operand(
                    self.model_source,
                    [INSTANCE, index | if out.wide { WIDE } else { 0 }],
                ),
                Item::Shape(index) => {
                    let leaf = &self.leaves[index];
                    if leaf.code[0] == BRICK
                        && hi.max(-lo)
                            > self
                                .surface
                                .map_or(super::selection::PART_BAND, |(_, band)| band)
                    {
                        return None;
                    }
                    out.operand(leaf.source, leaf.code)
                }
                Item::Op {
                    left,
                    right,
                    op,
                    scales,
                } => {
                    let min = op.kind() % 3 == 0;
                    let [a, b] = ranges[left];
                    let [mut c, mut d] = ranges[right];
                    let sub = op.is_subtract();
                    if sub {
                        (c, d) = (-d, -c);
                    }
                    let k = op.blend() * if scales { 2. } else { 1. };
                    if if min {
                        b + k < c || c > hi + k
                    } else {
                        a > d + k || d < lo - k
                    } {
                        out.work.push(Task::Visit(left, lo, hi));
                    } else if if min {
                        d + k < a || a > hi + k
                    } else {
                        c > b + k || b < lo - k
                    } {
                        if sub {
                            out.work.push(Task::Write([NEGATE, 0]));
                            out.work.push(Task::Visit(right, -hi, -lo));
                        } else {
                            out.work.push(Task::Visit(right, lo, hi));
                        }
                    } else {
                        // Parent output also lies in this cell's forward range.
                        let (lo, hi) = (lo.max(ranges[i][0]), hi.min(ranges[i][1]));
                        let (lo, hi) = if min { (lo, hi + k) } else { (lo - k, hi) };
                        out.work.push(Task::Write([
                            u32::from(op.kind()),
                            bits(if scales { -op.blend() } else { op.blend() }),
                        ]));
                        let (rlo, rhi) = if sub { (-hi, -lo) } else { (lo, hi) };
                        out.work.push(Task::Visit(right, rlo, rhi));
                        out.work.push(Task::Visit(left, lo, hi));
                    }
                }
            }
        }
        (out.code.len() / 2 <= MAX_OPS).then_some(())
    }

    fn grid(
        &self,
        root: usize,
        bounds: Aabb,
        limits: &[f64],
        offset: usize,
        data: &mut Vec<u32>,
    ) -> Option<()> {
        // Fixed-pose patches trace only inside their domain. The smaller
        // table changes pruning cost, never the precision of the surface.
        let bounded = data[27] != 0;
        let side = if bounded { data[27] as usize } else { SIDE };
        let cells = side.pow(3);
        if !bounds.is_finite() || bounds.is_empty() || data.len() + cells * limits.len() > MAX_WORDS
        {
            return None;
        }
        let step = (bounds.size() / side as f64).max(Vec3::splat(1e-4));
        let table = data.len();
        data.resize(table + cells * limits.len(), 0);
        data[offset..offset + 3].copy_from_slice(&xyz(bounds.min));
        data[offset + 3] = table as u32;
        data[offset + 4..offset + 7].copy_from_slice(&xyz(step.recip()));
        let steps = data.len();
        if !self.fields.is_empty() {
            if steps + cells > MAX_WORDS {
                return None;
            }
            data[if offset == 12 { 30 } else { 31 }] = steps as u32;
            data.resize(steps + cells, 0);
        }
        let mut ranges = vec![[-FAR, FAR]; self.items.len()];
        let mut blocks = HashMap::<Vec<u32>, u32>::new();
        let mut block = Block {
            skip: vec![None; self.items.len()],
            ..Default::default()
        };
        for cell in 0..cells {
            let v = Vec3::new(
                (cell % side) as f64,
                ((cell / side) % side) as f64,
                (cell / (side * side)) as f64,
            );
            let min = bounds.min + v * step;
            let edge =
                if !bounded && (v.min_element() == 0. || v.max_element() == (side - 1) as f64) {
                    let mut cell = Aabb::new(min, min + step).expand(0.002);
                    for i in 0..3 {
                        if v[i] == 0. {
                            cell.min[i] = f64::NEG_INFINITY;
                        }
                        if v[i] == (side - 1) as f64 {
                            cell.max[i] = f64::INFINITY;
                        }
                    }
                    Some(cell)
                } else {
                    None
                };
            // Prune each group in its own inverse-mapped domain. Edge
            // cells are unbounded and must stay valid for arbitrary poses.
            block.sources.clear();
            let domain = edge.unwrap_or_else(|| Aabb::new(min, min + step).expand(0.002));
            let mut max_stretch = 1.0_f64;
            block.sources.push(Source {
                stretch: 1.,
                domain,
                parent: 0,
                instruction: None,
                center: min + step * 0.5,
                radius: step.length() * 0.5 + 0.002,
                edge,
            });
            for map in &self.fields {
                let field = &map.field;
                let mut slope = 1.;
                let (parent, mapped, instruction) = if let Some((parent, frame, matrix)) = map.local
                {
                    let input = block.sources[parent].domain;
                    let support = field.support().transform(&frame);
                    if support.intersects(&input) && input.is_finite() {
                        // Map the whole cell, including the identity portion.
                        // Adding the unmapped box again widens every interior
                        // cell by the pull distance on each successive Grab.
                        let local = input.transform(&frame.inverse());
                        slope = field.lipschitz_in(local);
                        let displaced = field.source_bounds(&local).transform(&frame);
                        let padded = input.expand(field.max_displacement());
                        (
                            parent,
                            displaced.intersection(&padded),
                            Some([LOCAL_MAP, matrix]),
                        )
                    } else if support.intersects(&input) {
                        // Only transform the finite portion inside the support.
                        // Edge cells extend to infinity and cannot be rotated.
                        slope = field.lipschitz();
                        let inside = input.intersection(&support).transform(&frame.inverse());
                        let displaced = field.source_bounds(&inside).transform(&frame);
                        (parent, input.union(&displaced), Some([LOCAL_MAP, matrix]))
                    } else {
                        (parent, input, None)
                    }
                } else {
                    slope = field.lipschitz_in(domain);
                    (
                        0,
                        field.source_bounds(&domain),
                        field
                            .support()
                            .intersects(&domain)
                            .then_some([MAP, map.address]),
                    )
                };
                let stretch = slope * block.sources[parent].stretch;
                max_stretch = max_stretch.max(stretch);
                block.sources.push(Source {
                    stretch,
                    domain: mapped,
                    parent,
                    instruction,
                    center: if edge.is_none() {
                        mapped.center()
                    } else {
                        Vec3::ZERO
                    },
                    radius: mapped.size().length() * 0.5,
                    edge: edge.map(|_| mapped),
                });
            }
            if !self.fields.is_empty() {
                data[steps + cell] = bits(max_stretch.recip());
            }
            // Work backwards: every retained smooth op can widen the input
            // band of an earlier batch. Bounds already include each dab's k
            // and deformation displacement. Never prune on the original band
            // alone, since a later blend could bring an earlier dab into range.
            let mut band = WORLD_BAND;
            for batch in self.brushes.iter().rev() {
                let inactive = !batch.bounds.intersects(&domain.expand(band));
                block.skip[batch.last] = inactive.then_some(batch.first - 1);
                if !inactive {
                    band += batch.widening;
                }
            }
            self.intervals(
                0..=self.model_root.unwrap_or(root),
                &block.sources,
                &mut ranges,
            );
            for batch in &self.brushes {
                if let Some(previous) = block.skip[batch.last] {
                    ranges[batch.last] = ranges[previous];
                } else {
                    self.intervals(batch.first..=batch.last, &block.sources, &mut ranges);
                }
            }
            // Share the interval pass and deduplicate blocks across both
            // local tables, including all regions with identical code.
            for (variant, &limit) in limits.iter().enumerate() {
                block.field = 0;
                block.wide = false;
                block.code.clear();
                self.emit(root, -limit, limit, &ranges, &mut block)?;
                if bounded {
                    // This in-process plan bypasses worker deserialization.
                    // Enforce the shader stack limit on each emitted block.
                    let mut depth = 0;
                    for op in block.code.chunks_exact(2) {
                        match op[0] {
                            0..=5 => depth -= 1,
                            MAP | LOCAL_MAP | NEGATE => (),
                            _ => depth += 1,
                        }
                        if depth > 32 {
                            return None;
                        }
                    }
                }
                let start = *blocks.entry(block.code.clone()).or_insert_with(|| {
                    let base = data.len() as u32;
                    data.push(block.code.len() as u32 / 2);
                    data.extend_from_slice(&block.code);
                    base
                });
                data[table + variant * cells + cell] = start;
            }
            if data.len() > MAX_WORDS {
                return None;
            }
        }
        Some(())
    }
}

/// A fixed-pose brush or cold transform needs no instance calls. Compile
/// just the ray interval being replaced, including all surrounding CSG.
/// This stays on the input thread, so bound the interval work separately
/// from the worker's much larger reusable selection plan.
pub(crate) fn patch(list: &sdf_core::EditList, bounds: Aabb) -> Option<Vec<u32>> {
    patch_with_bricks(list, bounds, None, None)
}

pub(crate) fn patch_with_bricks(
    list: &sdf_core::EditList,
    bounds: Aabb,
    bricks: Option<PartGrid>,
    texture: Option<(Arc<DeformField>, [f32; 4])>,
) -> Option<Vec<u32>> {
    compile_patch(list, bounds, bricks, texture, None)
}

pub(crate) fn surface_patch(
    list: &sdf_core::EditList,
    bounds: Aabb,
    grid: [f32; 4],
    surface: &super::surface::Surface,
) -> Option<Vec<u32>> {
    compile_patch(
        list,
        bounds,
        Some((surface.prefix(), grid)),
        None,
        Some((surface.origin, surface.band())),
    )
}

fn compile_patch(
    list: &sdf_core::EditList,
    bounds: Aabb,
    bricks: Option<PartGrid>,
    texture: Option<(Arc<DeformField>, [f32; 4])>,
    surface: Option<([f32; 3], f64)>,
) -> Option<Vec<u32>> {
    if list.is_empty() || list.has_explicit_materials() || list.len() > 256 {
        return None;
    }
    let mut tree = Tree {
        surface,
        bricks,
        texture,
        ..Default::default()
    };
    let mut words = vec![0; HEADER];
    let mut root = None;
    let mut lip = 1.0_f64;
    let mut support = Aabb::empty();
    for edit in list.edits() {
        let (node, field) = match &edit.node {
            Node::Deform { child, field } => (child.as_ref(), Some(field)),
            node => (node, None),
        };
        tree.bind(field)?;
        if surface.is_none() {
            lip = lip.max(edit.node.lipschitz());
        }
        if lip > MAX_LOCAL_STRETCH {
            return None;
        }
        let next = tree.node(node, Mat4::IDENTITY, &mut words)?;
        if tree.items.len() > 2048 || tree.constants.len() > MAX_WORDS {
            return None;
        }
        root = Some(match root {
            None => next,
            Some(left) => tree.push(Item::Op {
                left,
                right: next,
                op: edit.op,
                scales: false,
            }),
        });
    }
    if surface.is_some() {
        if !tree.used_bricks {
            return None;
        }
        // The baked operand supplies its own spatial slope bound. Only
        // live maps can stretch its lookup coordinate. Product chains
        // restart at each sibling and each World source.
        let mut slopes = vec![1.];
        for m in &tree.fields {
            let parent = m.local.map_or(0, |(index, _, _)| index);
            let slope = slopes[parent] * m.field.lipschitz();
            slopes.push(slope);
            lip = lip.max(slope);
        }
        if lip > MAX_LOCAL_STRETCH {
            return None;
        }
        words[6] = 1;
    }
    // A broad patch over complex geometry combined with a high stretch
    // bound can monopolize the GPU for hundreds of ms. Small dabs, simple
    // parts and the more finely pruned worker plans stay eligible.
    if !tree.used_bricks && lip > 2.5 && tree.items.len() > 64 && bounds.size().max_element() > 1. {
        return None;
    }
    for m in &tree.fields {
        let area = m.field.support();
        support = support.union(&m.local.map_or(area, |(_, frame, _)| area.transform(&frame)));
    }
    if !support.is_empty() {
        let area = support.expand(0.002);
        words[48..51].copy_from_slice(&xyz(area.min));
        words[52..55].copy_from_slice(&xyz(area.max));
    }
    words[55] = bits(lip.recip());
    words[27] = if tree.items.len() <= 512 { 7 } else { 4 };
    // A shorter output band leaves room for ancestor blends in the atlas.
    if tree.fields.iter().any(|m| m.address == u32::MAX) {
        if !tree.used_bricks {
            return None;
        }
        words[5] = 1;
    }
    words[3] = u32::from(tree.used_bricks);
    let band = if tree.used_bricks { 0.12 } else { WORLD_BAND };
    words[4] = bits(band);
    tree.grid(root?, bounds, &[band], 12, &mut words)?;
    words[2] = words.len() as u32;
    if words.len() + tree.constants.len() > MAX_WORDS {
        return None;
    }
    words.extend_from_slice(bytemuck::cast_slice(&tree.constants));
    Some(words)
}

pub(super) fn plan(model: &Model, id: &str, h: f64, edits: &[Edit]) -> Option<Vec<u32>> {
    plan_deformed(model, id, h, edits, None)
}

pub(super) fn plan_deformed(
    model: &Model,
    id: &str,
    h: f64,
    edits: &[Edit],
    base: Option<&Arc<DeformField>>,
) -> Option<Vec<u32>> {
    let mut selection = model.ordered_selection(id)?;
    let scene = model.compile().ok()?.to_node();
    let mut scene_lip = scene.lipschitz();
    if scene.lipschitz() > MAX_LOCAL_STRETCH {
        let cache = super::part_cache::Warps::from_plan(
            model,
            id,
            &super::part_cache::plan_part_warps(model, id, h),
        )?;
        if !cache.apply(&mut selection.solid) {
            return None;
        }
        // Only the selected operand is substituted. Include the analytic
        // bound of other branches, even with identical brush parameters.
        fn static_lip(expr: &OrderedExpr) -> f64 {
            match expr {
                OrderedExpr::Instance(_) => 1.,
                OrderedExpr::Static(node, _) => node.lipschitz(),
                OrderedExpr::Combine { left, right, .. } => static_lip(left).max(static_lip(right)),
            }
        }
        if static_lip(&selection.expression) > MAX_LOCAL_STRETCH {
            return None;
        }
        scene_lip = static_lip(&selection.expression);
    }
    let mut words = vec![0; HEADER];
    // Word zero disables material lookup in the shared read-only binding.
    words[1] = MAGIC;
    words[11] = selection.poses.len() as u32;
    words[7] = bits(h);
    let mut world = Tree::default();
    let mut local = Tree::default();
    world.bind(base)?;
    world.model_source = world.source;
    let model_root = world.expression(&selection.expression, &mut words)?;
    world.model_root = Some(model_root);
    let mut root = model_root;
    let mut brush = Aabb::empty();
    for (index, edit) in edits.iter().enumerate() {
        // Batching only changes compiler work. Each surviving dab still
        // folds independently, in order, against the entire preceding result.
        if index % BRUSH_BATCH_SIZE == 0 {
            world.brushes.push(BrushBatch {
                first: world.items.len(),
                last: 0,
                bounds: Aabb::empty(),
                widening: 0.,
            });
        }
        let (node, field) = match &edit.node {
            Node::Deform { child, field } => (child.as_ref(), Some(field)),
            node => (node, None),
        };
        world.bind(field)?;
        // A sphere dab farther away than k + the surface band preserves
        // the clamped field there, for any incoming value. This remains
        // true under composition. Hard dabs never widen the needed band.
        if edit.op.blend() > 0. {
            brush = brush.union(&edit.aabb.expand(SURFACE_BAND + 0.002));
        }
        let right = world.node(node, Mat4::IDENTITY, &mut words)?;
        root = world.push(Item::Op {
            left: root,
            right,
            op: edit.op,
            scales: false,
        });
        let batch = world.brushes.last_mut()?;
        batch.last = root;
        batch.widening += edit.op.blend();
        batch.bounds =
            if edit.has_distance_bound() && (edit.op.is_subtract() || edit.op.kind() % 3 == 0) {
                batch.bounds.union(&edit.aabb)
            } else {
                Aabb::infinite()
            };
        if words.len() + world.constants.len() > MAX_WORDS {
            return None;
        }
    }
    // Both tables address one deformation arena.
    local.constants = std::mem::take(&mut world.constants);
    let shape = local.node(&selection.solid, Mat4::IDENTITY, &mut words)?;
    world.constants = std::mem::take(&mut local.constants);
    // During a gesture scale is in [0.5,2]. In local units the largest
    // influence occurs when shrinking (the part's own k shrinks with it).
    let support = |index, scale| {
        super::selection::band_bounds(
            &selection.solid,
            world.moving_range(index, -SURFACE_BAND, SURFACE_BAND, scale, true) / scale,
        )
    };
    let bounds = support(model_root, 1.);
    let small = support(model_root, 0.5);
    words[40..43].copy_from_slice(&xyz(small.min));
    words[44..47].copy_from_slice(&xyz(small.max));
    if !bounds.is_finite() || bounds.is_empty() {
        return None;
    }
    words[32..35].copy_from_slice(&xyz(bounds.min));
    words[36..39].copy_from_slice(&xyz(bounds.max));
    words[28] = MODE;
    let local_lip = scene_lip.max(selection.solid.lipschitz());
    if local_lip > MAX_LOCAL_STRETCH {
        return None;
    }
    let domain = scene.aabb().expand(0.4);
    world.grid(root, domain, &[WORLD_BAND], 12, &mut words)?;
    // The local program needs both signs, even for subtractive operands.
    let range = |index| world.moving_range(index, -WORLD_BAND, WORLD_BAND, 0.5, false) * 2.;
    let mut limits = vec![range(model_root)];
    if !brush.is_empty() {
        let wide = support(root, 0.5);
        words[19] = 1;
        words[56..59].copy_from_slice(&xyz(brush.min));
        words[60..63].copy_from_slice(&xyz(brush.max));
        words[64..67].copy_from_slice(&xyz(wide.min));
        words[68..71].copy_from_slice(&xyz(wide.max));
        limits.push(range(root));
    }
    local.grid(
        shape,
        selection.solid.aabb().expand(0.35),
        &limits,
        20,
        &mut words,
    )?;
    // Reuse the same range_constant() and deform_map() as the world bake.
    words[2] = words.len() as u32;
    if words.len() + world.constants.len() > MAX_WORDS {
        return None;
    }
    let mut support = Aabb::empty();
    let mut lipschitz = 1.0_f64;
    for map in &world.fields {
        let bounds = map.field.support();
        support = support.union(
            &map.local
                .map_or(bounds, |(_, frame, _)| bounds.transform(&frame)),
        );
        if map.local.is_none() {
            lipschitz = lipschitz.max(map.field.lipschitz());
        }
    }
    lipschitz *= local_lip;
    if local_lip > 1. && lipschitz > MAX_LOCAL_STRETCH {
        return None;
    }
    if !local.fields.is_empty() {
        let mut area = Aabb::empty();
        for map in &local.fields {
            area = area.union(&map.field.support().transform(&map.local?.1));
        }
        words[29] = 1;
        words[72..75].copy_from_slice(&xyz(area.min));
        words[76..79].copy_from_slice(&xyz(area.max));
    }
    if !support.is_empty() {
        let support = support.expand(0.002);
        words[48..51].copy_from_slice(&xyz(support.min));
        words[52..55].copy_from_slice(&xyz(support.max));
    }
    words[51] = bits(base.map_or(0., |f| f.max_displacement()));
    words[55] = bits(lipschitz.recip());
    let old = Footprint::decode(&words)?.posed(&selection.poses);
    words[4..7].copy_from_slice(&xyz(old.min));
    words[8..11].copy_from_slice(&xyz(old.max));
    words.extend_from_slice(bytemuck::cast_slice(&world.constants));
    Some(words)
}

#[derive(Clone)]
struct Footprint {
    support: Aabb,
    displacement: f64,
    local: Aabb,
    small: Aabb,
    brush: Option<(Aabb, Aabb)>,
    local_warps: Option<Aabb>,
}

#[derive(Clone)]
pub(crate) struct Program {
    footprint: Footprint,
    pub buffer: wgpu::Buffer,
    pub original: Aabb,
    pub copies: usize,
    pub spacing: f64,
}

fn point(words: &[u32], i: usize) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|j| f32::from_bits(words[i + j]) as f64))
}

// Validate both tables and every block just once, including instruction
// boundaries. A local call adds at most 16 slots to the world stack.
fn valid(words: &[u32]) -> bool {
    if !(HEADER..=MAX_WORDS).contains(&words.len())
        || words[0] != 0
        || words[1] != MAGIC
        || words[28] != MODE
        || words[27] != 0
        || words[29] > 1
        || words[19] > 1
        || !(1..=super::selection::MAX_INSTANCES as u32).contains(&words[11])
    {
        return false;
    }
    let arena = words[2] as usize;
    if !(HEADER..=words.len()).contains(&arena) {
        return false;
    }
    let Some(fields) = crate::deform::record_addresses(bytemuck::cast_slice(&words[arena..]))
    else {
        return false;
    };
    let primitives = words[15] as usize;
    if !(HEADER..=words.len()).contains(&primitives)
        || (primitives - HEADER) % STRIDE != 0
        || !words[HEADER..primitives]
            .iter()
            .all(|n| f32::from_bits(*n).is_finite())
    {
        return false;
    }
    for offset in [12, 20] {
        let table = words[offset + 3] as usize;
        let end = if offset == 12 {
            words[23] as usize
        } else {
            arena
        };
        let entries = if offset == 20 {
            CELLS * (1 + words[19] as usize)
        } else {
            CELLS
        };
        let inv = point(words, offset + 4);
        if !point(words, offset).is_finite()
            || !inv.is_finite()
            || inv.min_element() <= 0.
            || end > arena
            || table >= end
            || end - table <= entries
        {
            return false;
        }
        let mut pc = table + entries;
        let steps = words[if offset == 12 { 30 } else { 31 }] as usize;
        if steps != 0 {
            if steps != pc
                || end - pc <= CELLS
                || words[pc..pc + CELLS].iter().any(|v| {
                    let step = f32::from_bits(*v);
                    !(step > 0. && step <= 1.)
                })
            {
                return false;
            }
            pc += CELLS;
        }
        let mut starts = vec![false; end - table];
        while pc < end {
            starts[pc - table] = true;
            let n = words[pc] as usize;
            pc += 1;
            if n > MAX_OPS || 2 * n > end - pc {
                return false;
            }
            let mut depth = 0;
            let mut instances = 0u32;
            for pair in words[pc..pc + 2 * n].chunks_exact(2) {
                let arg = pair[1] as usize;
                match pair[0] {
                    0..=5 if depth >= 2 && f32::from_bits(pair[1]).is_finite() => depth -= 1,
                    INSTANCE
                        if offset == 12
                            && (pair[1] & !WIDE) < words[11]
                            && (pair[1] & WIDE == 0 || words[19] == 1) =>
                    {
                        let bit = 1 << (pair[1] & !WIDE);
                        if instances & bit != 0 {
                            return false;
                        }
                        instances |= bit;
                        depth += 1;
                    }
                    MAP if arg == 0 || (offset == 12 && fields.binary_search(&pair[1]).is_ok()) => {
                    }
                    LOCAL_MAP
                        if (HEADER..primitives).contains(&arg)
                            && (arg - HEADER) % STRIDE == 0
                            && fields.binary_search(&words[arg + 12]).is_ok() => {}
                    NEGATE if depth > 0 => {}
                    CONSTANT if f32::from_bits(pair[1]).is_finite() => depth += 1,
                    10..=14 | 20 | 22..=24
                        if (HEADER..primitives).contains(&arg) && (arg - HEADER) % STRIDE == 0 =>
                    {
                        if pair[0] >= FIRST_GRID
                            && (point(words, arg + 16).min_element() <= 0.
                                || words[arg + 19] & !0x007f7f7f != 0)
                        {
                            return false;
                        }
                        depth += 1
                    }
                    _ => return false,
                }
                if depth > 16 {
                    return false;
                }
            }
            if depth != 1 {
                return false;
            }
            pc += 2 * n;
        }
        if words[table..table + entries].iter().any(|&v| {
            let p = v as usize;
            p < table || p >= end || !starts[p - table]
        }) {
            return false;
        }
    }
    true
}

impl Footprint {
    fn decode(words: &[u32]) -> Option<Self> {
        let bounds = |i| {
            let b = Aabb::new(point(words, i), point(words, i + 4));
            (b.is_finite() && !b.is_empty()).then_some(b)
        };
        let displacement = f32::from_bits(words[51]) as f64;
        if !displacement.is_finite() || displacement < 0. {
            return None;
        }
        Some(Self {
            displacement,
            local_warps: if words[29] == 1 {
                Some(bounds(72)?)
            } else {
                None
            },
            support: bounds(48)?,
            local: bounds(32)?,
            small: bounds(40)?,
            brush: if words[19] == 1 {
                Some((bounds(56)?, bounds(64)?))
            } else {
                None
            },
        })
    }

    fn posed(&self, poses: &[Mat4]) -> Aabb {
        let local = if poses[0].x_axis.truncate().length() < 1. - 1e-8 {
            self.small
        } else {
            self.local
        };
        poses.iter().fold(Aabb::empty(), |mut patch, pose| {
            patch = patch.union(&self.deformed_bounds(local.transform(pose)));
            // Extra reach requires BOTH a nearby brush and a contributing
            // instance. The dab box is already in deformed world space.
            if let Some((brush, wide)) = self.brush {
                let reach = self.deformed_bounds(wide.transform(pose));
                if reach.intersects(&brush) {
                    patch = patch.union(&reach.intersection(&brush));
                }
            }
            patch
        })
    }

    fn deformed_bounds(&self, bounds: Aabb) -> Aabb {
        if self.displacement == 0. {
            return bounds;
        }
        // Outside support the inverse is identity. Inside, the preimage
        // cannot extend beyond the model field's displacement bound.
        let expanded = bounds.expand(self.displacement + 0.002);
        if expanded.intersects(&self.support) {
            bounds.union(&expanded.intersection(&self.support))
        } else {
            bounds
        }
    }
}

impl Program {
    pub fn warp_bounds(&self, poses: &[Mat4]) -> Option<Aabb> {
        let area = self.footprint.local_warps?;
        Some(
            poses
                .iter()
                .fold(Aabb::empty(), |b, pose| b.union(&area.transform(pose)))
                .expand(self.footprint.displacement + 0.002),
        )
    }

    pub fn posed_bounds(&self, poses: &[Mat4]) -> Aabb {
        self.footprint.posed(poses)
    }

    pub fn new(device: &wgpu::Device, words: &[u32]) -> Option<Self> {
        if !valid(words) {
            return None;
        }
        let footprint = Footprint::decode(words)?;
        let step = f32::from_bits(words[55]);
        let original = Aabb::new(point(words, 4), point(words, 8));
        let spacing = f32::from_bits(words[7]) as f64;
        if !spacing.is_finite()
            || spacing <= 0.
            || !(step > 0. && step <= 1.)
            || !original.is_finite()
            || original.is_empty()
        {
            return None;
        }
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Ordered selection programs"),
            contents: bytemuck::cast_slice(words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Some(Self {
            buffer,
            original,
            footprint,
            copies: words[11] as usize,
            spacing,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Decode the transfer format, including cell lookup, rather than evaluating
    // the unpruned expression that the worker used to generate it.
    fn sample(w: &[u32], poses: &[Mat4], p: Vec3, base: usize) -> f64 {
        sample_table(w, poses, p, base, 0)
    }

    fn sample_table(w: &[u32], poses: &[Mat4], p: Vec3, base: usize, variant: usize) -> f64 {
        let v = (p - point(w, base)) * point(w, base + 4);
        let side = if w[27] == 0 { SIDE } else { w[27] as usize };
        let v = v.clamp(Vec3::ZERO, Vec3::splat((side - 1) as f64));
        let cell = v.x as usize + side * (v.y as usize + side * v.z as usize);
        let start = w[w[base + 3] as usize + cell + variant * CELLS] as usize;
        let mut stack = Vec::<f64>::new();
        let scale = poses[0].x_axis.truncate().length();
        let world = p;
        let mut p = p;
        for pair in w[start + 1..][..2 * w[start] as usize].chunks_exact(2) {
            let i = pair[1] as usize;
            let x = f32::from_bits(pair[1]) as f64;
            let val = match pair[0] {
                LOCAL_MAP => {
                    let mut inverse = Mat4::IDENTITY;
                    for j in 0..3 {
                        *inverse.col_mut(j) =
                            point(w, i + 4 * j).extend(f32::from_bits(w[i + 4 * j + 3]) as f64);
                    }
                    let inverse = inverse.transpose();
                    let q = inverse.transform_point3(p);
                    let mapped = crate::deform::map(
                        bytemuck::cast_slice(&w[w[2] as usize..]),
                        w[i + 12] << 8,
                        q,
                    );
                    p += inverse.transpose().transform_vector3(mapped - q);
                    continue;
                }
                MAP => {
                    p = crate::deform::map(
                        bytemuck::cast_slice(&w[w[2] as usize..]),
                        pair[1] << 8,
                        world,
                    );
                    continue;
                }
                INSTANCE => {
                    let index = (pair[1] & !WIDE) as usize;
                    let variant = usize::from(pair[1] & WIDE != 0);
                    sample_table(
                        w,
                        poses,
                        poses[index].inverse().transform_point3(p),
                        20,
                        variant,
                    ) * scale
                }
                NEGATE => -stack.pop().unwrap(),
                CONSTANT => x,
                0..=5 => {
                    let b = stack.pop().unwrap();
                    let a = stack.pop().unwrap();
                    let k = if x < 0. { -x * scale } else { x };
                    [
                        EditOp::Union,
                        EditOp::Subtract,
                        EditOp::Intersect,
                        EditOp::SmoothUnion { k },
                        EditOp::SmoothSubtract { k },
                        EditOp::SmoothIntersect { k },
                    ][pair[0] as usize]
                        .fold(a, b)
                }
                op => {
                    let f = |j| f32::from_bits(w[i + j]) as f64;
                    let row = |j| point(w, i + j).dot(p) + f(j + 3);
                    let mut q = Vec3::new(row(0), row(4), row(8));
                    let op = if op >= FIRST_GRID {
                        let cell = point(w, i + 16);
                        let half = Vec3::from_array(std::array::from_fn(|j| {
                            ((w[i + 19] >> (8 * j)) & 255) as f64
                        }));
                        q -= ((q / cell) + Vec3::splat(0.5)).floor().clamp(-half, half) * cell;
                        op - FIRST_GRID + FIRST_PRIM
                    } else {
                        op
                    };
                    match op {
                        10 => q.length() - f(12),
                        11 => {
                            let d = q - point(w, i + 12);
                            let delta = point(w, i + 16);
                            (d - delta * (d.dot(delta) * f(19)).clamp(0., 1.)).length() - f(15)
                        }
                        12 => {
                            let d = q.abs() - point(w, i + 12);
                            d.max(Vec3::ZERO).length() + d.max_element().min(0.) - f(15)
                        }
                        13 => {
                            let a = q.x.hypot(q.z) - f(12);
                            let b = q.y.abs() - f(13);
                            a.max(0.).hypot(b.max(0.)) + a.max(b).min(0.)
                        }
                        14 => (q.x.hypot(q.z) - f(12)).hypot(q.y) - f(13),
                        _ => panic!("unsupported ordered opcode {op}"),
                    }
                }
            };
            stack.push(val);
        }
        assert_eq!(stack.len(), 1);
        stack[0]
    }

    fn transformed_part(model: &Model, id: &str, scale: f64) -> Model {
        let layout = model.layout();
        let index = layout.parts.iter().position(|p| p.id == id).unwrap();
        let part = &layout.parts[index];
        let mut values = layout.values.clone();
        values[part.start] += if id == "ear_cup" { -2.6 } else { 0.47 };
        values[part.start + 4] += 33.;
        // Scale the selected dimensions and all descendant lengths.
        let mut inside = vec![false; layout.parts.len()];
        for (j, p) in layout.parts.iter().enumerate() {
            inside[j] = j == index || p.parent.is_some_and(|k| inside[k]);
            if inside[j] {
                for i in p.start..p.start + p.count {
                    if !(p.start + 3..p.start + 6).contains(&i) && (j != index || i >= p.start + 6)
                    {
                        values[i] *= scale;
                    }
                }
            }
        }
        model.bind_values(&values).unwrap()
    }

    #[test]
    fn brush_can_create_a_surface_beyond_the_unedited_footprint() {
        let model = Model::from_json(
            r#"{"version":1,"parts":[
            {"id":"ball","shape":"sphere","radius":0.3}
        ]}"#,
        )
        .unwrap();
        let dab = Edit::new(
            EditOp::SmoothUnion { k: 0.25 },
            Node::translate(Vec3::X * 0.7, Node::sphere(0.3)),
        );
        let w = plan(&model, "ball", 0.018, &[dab]).unwrap();
        assert!(valid(&w));
        let bounds = Footprint::decode(&w).unwrap();
        let original = Aabb::new(point(&w, 4), point(&w, 8));
        let bridge = Vec3::X * 0.35;
        assert!(!bounds.local.contains(bridge));
        assert!(original.contains(bridge));
        assert!(sample(&w, &[Mat4::IDENTITY], bridge, 12) < 0.);
        // A rigid handoff must restore the gap and stop tracing the old
        // brush location once the part has moved clear of the blend.
        let away = [Mat4::from_translation(-Vec3::X * 2.)];
        assert!(sample(&w, &away, bridge, 12) > 0.);
        assert!(!bounds.posed(&away).contains(bridge));
    }

    #[test]
    fn later_blend_reaches_a_dab_outside_the_original_cell_band() {
        let model = Model::from_json(
            r#"{"version":1,"parts":[{"id":"ball","shape":"sphere","radius":0.3}]}"#,
        )
        .unwrap();
        // Both operands have distance 0.4 at p. The first batch alone
        // misses the 0.25 band, but the final smooth union reduces it to 0.2.
        let p = Vec3::Z * 0.6;
        let sphere = Node::translate(Vec3::Z * 1.1, Node::sphere(0.1));
        let mut edits = vec![Edit::new(EditOp::Union, sphere.clone()); BRUSH_BATCH_SIZE];
        edits.push(Edit::new(EditOp::SmoothUnion { k: 0.8 }, sphere));
        let w = plan(&model, "ball", 0.018, &edits).unwrap();
        let poses = [Mat4::from_translation(Vec3::X * 1.65)];
        assert!((sample(&w, &poses, p, 12) - 0.2).abs() < 2e-5);
    }

    #[test]
    fn full_document_of_sparse_dabs_compiles_but_one_overloaded_cell_declines() {
        use sdf_core::sculpt_document;
        let model = Model::from_json(
            r#"{"version":1,"parts":[{"id":"ball","shape":"sphere","radius":3}]}"#,
        )
        .unwrap();
        let mut list = model.compile().unwrap();
        // Exercise the file format's entire history capacity. No individual
        // cell needs the entire suffix, even though its raw tree has 8193 items.
        let mut probes = Vec::new();
        for i in 0..4096 {
            let p = Vec3::new((i % 16) as f64, ((i / 16) % 16) as f64, (i / 256) as f64) * 0.4
                - Vec3::splat(3.);
            let op = if i % 2 == 0 {
                EditOp::Subtract
            } else {
                EditOp::Union
            };
            list.push(op, Node::translate(p, Node::sphere(0.13)));
            if i % 113 == 0 || i == 4095 {
                probes.extend([p, p + Vec3::Y * 0.12]);
            }
        }
        let words = sculpt_document::encode_project("sculpt", &list, Some(&model)).unwrap();
        let doc = sculpt_document::decode(&words).unwrap();
        let w = super::super::selection::plan_project_selection(&doc, "ball", 0.018, 0).unwrap();
        assert!(valid(&w));
        let moved = model.patch(&[("ball.center.0".to_owned(), 0.22)]).unwrap();
        let poses = moved.part_poses("ball", 0, None, None, 1.).unwrap();
        let oracle = sculpt_document::rebase(&model, &doc.list, &moved).unwrap();
        for p in probes {
            let got = sample(&w, &poses, p, 12).clamp(-WORLD_BAND, WORLD_BAND);
            let expected = oracle.eval(p).clamp(-WORLD_BAND, WORLD_BAND);
            assert!((got - expected).abs() < 2e-5, "{p:?}: {got} vs {expected}");
        }

        // Even a much shorter history may legitimately exceed the GPU budget.
        // Never accept a partially emitted block or drop its last operations.
        let mut dense = model.compile().unwrap();
        for i in 0..600 {
            let op = if i % 2 == 0 {
                EditOp::Subtract
            } else {
                EditOp::Union
            };
            dense.push(op, Node::translate(Vec3::Z * 3., Node::sphere(0.13)));
        }
        let doc = sculpt_document::SculptDocument {
            scene: "sculpt",
            model: Some(model),
            list: dense,
        };
        assert!(
            super::super::selection::plan_project_selection(&doc, "ball", 0.018, 0)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn long_mirrored_history_spanning_grab_matches_the_rebased_field() {
        use sdf_core::{EditSession, Symmetry, Warp, sculpt_document};
        let model = Model::from_json(include_str!("../../../../web/models/elephant.json")).unwrap();
        let mut session = EditSession::from_edit_list(model.compile().unwrap());
        let sym = Symmetry::new(1, Vec3::new(0.07, 0., 0.)).unwrap();
        for i in 0..192 {
            let center = Vec3::new(0.2 + 0.055 * (i % 24) as f64, 0.13 * (i / 24) as f64, 1.94);
            let op = if i / 24 % 2 == 0 {
                EditOp::SmoothUnion { k: 0.08 }
            } else {
                EditOp::SmoothSubtract { k: 0.1 }
            };
            session.add(op, Node::mirrored_sphere(sym, center, 0.22));
            if i == 137 {
                let grab = Warp::grab(center, 0.73, Vec3::Y * 0.19)
                    .unwrap()
                    .with_symmetry(sym)
                    .unwrap();
                assert!(session.set_deformation(session.deformation().appended(grab)));
            }
        }
        let list = session.composed_list();
        let document = sculpt_document::encode_project("sculpt", &list, Some(&model)).unwrap();
        let doc = sculpt_document::decode(&document).unwrap();
        let w = super::super::selection::plan_project_selection(&doc, "head", 0.018, 0).unwrap();
        assert!(valid(&w));
        for scale in [0.6, 1.4] {
            let moved = transformed_part(&model, "head", scale);
            let poses = moved.part_poses("head", 0, None, None, scale).unwrap();
            let oracle = sculpt_document::rebase(&model, &doc.list, &moved).unwrap();
            for x in -18..=18 {
                for y in -2..=11 {
                    let p = Vec3::new(
                        x as f64 * 0.09,
                        y as f64 * 0.1,
                        1.94 + ((x + y) % 5) as f64 * 0.063,
                    );
                    let got = sample(&w, &poses, p, 12).clamp(-WORLD_BAND, WORLD_BAND);
                    let expected = oracle.eval(p).clamp(-WORLD_BAND, WORLD_BAND);
                    assert!(
                        (got - expected).abs() < 2e-5,
                        "{scale} {p:?}: {got} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn clustered_dabs_widen_only_nearby_head_evaluations() {
        use sdf_core::{EditSession, Symmetry, Warp, sculpt_document};
        let model = Model::from_json(include_str!("../../../../web/models/elephant.json")).unwrap();
        let clean = plan(&model, "head", 0.018, &[]).unwrap();
        let mut session = EditSession::from_edit_list(model.compile().unwrap());
        let sym = Symmetry::new(1, Vec3::new(0.08, 0., 0.)).unwrap();
        for row in 0..3 {
            for i in 0..21 {
                let center = Vec3::new(0.25 + 0.058 * i as f64, 0.2 + 0.21 * row as f64, 1.94);
                let op = if row == 1 {
                    EditOp::SmoothSubtract { k: 0.2 }
                } else {
                    EditOp::SmoothUnion { k: 0.2 }
                };
                session.add(op, Node::mirrored_sphere(sym, center, 0.4));
            }
        }
        let grab = Warp::grab(Vec3::new(1., 0.35, 1.9), 0.76, Vec3::Y * 0.29)
            .unwrap()
            .with_symmetry(sym)
            .unwrap();
        for warp in [false, true] {
            if warp {
                assert!(session.set_deformation(session.deformation().appended(grab)));
            }
            let doc = sculpt_document::SculptDocument {
                scene: "sculpt",
                model: Some(model.clone()),
                list: session.composed_list(),
            };
            let mut w =
                super::super::selection::plan_project_selection(&doc, "head", 0.018, 0).unwrap();
            assert!(valid(&w));
            assert_eq!(w[19], 1);
            // The stroke lies inside the head footprint. It must not
            // expand that footprint or force distant calls to go wide.
            assert_eq!(&w[4..11], &clean[4..11]);
            assert_eq!(&w[32..47], &clean[32..47]);
            let table = w[15] as usize;
            let wide = w[table..table + CELLS]
                .iter()
                .filter(|&&ptr| {
                    let pc = ptr as usize;
                    w[pc + 1..][..2 * w[pc] as usize]
                        .chunks_exact(2)
                        .any(|op| op[0] == INSTANCE && op[1] & WIDE != 0)
                })
                .count();
            assert!(wide > 0 && wide < CELLS / 4, "{wide}/{CELLS}");
            for scale in [0.5, 1., 1.6] {
                let candidate = transformed_part(&model, "head", scale);
                let poses = candidate.part_poses("head", 0, None, None, scale).unwrap();
                let oracle = sculpt_document::rebase(&model, &doc.list, &candidate).unwrap();
                for i in -23..=23 {
                    for j in -9..=14 {
                        let p = Vec3::new(
                            i as f64 * 0.107,
                            0.38 + j as f64 * 0.097,
                            1.94 + ((i + j) % 7) as f64 * 0.085,
                        );
                        let got = sample(&w, &poses, p, 12).clamp(-WORLD_BAND, WORLD_BAND);
                        let expected = oracle.eval(p).clamp(-WORLD_BAND, WORLD_BAND);
                        assert!(
                            (got - expected).abs() < 2e-5,
                            "{scale} {p:?} {got} vs {expected}"
                        );
                    }
                }
            }
            let second = w[23] as usize + CELLS;
            w[second] = u32::MAX;
            assert!(!valid(&w));
        }
    }

    #[test]
    fn all_elephant_selections_match_recompiled_edits() {
        let model = Model::from_json(include_str!("../../../../web/models/elephant.json")).unwrap();
        let layout = model.layout();
        assert_eq!(layout.parts.len(), 39);
        let published = model.compile().unwrap().to_node();
        let mut seed = 1543u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as f64 / u32::MAX as f64
        };
        for (index, part) in layout.parts.iter().enumerate() {
            let id = &part.id;
            let w = super::super::selection::plan_selection(&model, id, 0.125 / 7., 0).unwrap();
            assert!(valid(&w), "{id} {} words", w.len());
            let scale = if index % 2 == 0 { 0.6 } else { 1.6 };
            let candidate = transformed_part(&model, id, scale);
            let poses = candidate.part_poses(id, 0, None, None, scale).unwrap();
            let oracle = candidate.compile().unwrap().to_node();
            let selected = model.ordered_selection(id).unwrap();
            let local = selected.solid.aabb().expand(0.1);
            let start = if scale < 1. { 40 } else { 32 };
            let support = Aabb::new(point(&w, start), point(&w, start + 4));
            let original = Aabb::new(point(&w, 4), point(&w, 8));
            let patch = poses
                .iter()
                .fold(original, |b, p| b.union(&support.transform(p)));
            for i in 0..320 {
                let u = Vec3::new(random(), random(), random());
                let p = if i < 240 {
                    let copies = if i < 160 { &poses } else { &selected.poses };
                    copies[i % copies.len()].transform_point3(local.min + u * local.size())
                } else {
                    (u - Vec3::splat(0.5)) * 9.
                };
                let got = sample(&w, &poses, p, 12).clamp(-0.25, 0.25);
                let reference = oracle.eval(p).clamp(-0.25, 0.25);
                if !patch.contains(p) {
                    // Outside the patch, the renderer still traces the published scene.
                    let old = published.eval(p).clamp(-0.025, 0.025);
                    assert!(
                        (old - reference.clamp(-0.025, 0.025)).abs() < 2e-5,
                        "{id} missed {p:?}"
                    );
                }
                assert!(
                    (got - reference).abs() < 2e-5,
                    "{id} {p:?} {got} vs {reference}"
                );
            }
        }
    }

    #[test]
    fn small_dabs_stay_analytic_when_a_large_warp_patch_exceeds_budget() {
        use sdf_core::{Warp, model::LocalEdit};
        let model = Model::from_json(include_str!("../../../../web/models/elephant.json")).unwrap();
        let p = Vec3::new(0.25, 0.35, 1.94);
        let pull = LocalEdit::warp(Warp::grab(p, 1., Vec3::Y * 0.48).unwrap());
        let model = model.sculpted("head", &[pull.clone(), pull]).unwrap();
        let list = model.compile().unwrap();
        let broad = Aabb::from_center_half(p, Vec3::splat(1.5));
        assert!(patch(&list, broad).is_none());
        let source = Arc::new(model.part_brick_source("head").unwrap());
        let cached =
            patch_with_bricks(&list, broad, Some((source, [0., 0., 0., 0.03])), None).unwrap();
        assert_eq!(cached[3], 1);
        assert!(patch(&list, Aabb::from_center_half(p, Vec3::splat(0.3))).is_some());
        assert!(valid(&plan(&model, "head", 0.018, &[]).unwrap()));
    }

    #[test]
    fn local_patch_and_moving_program_preserve_nested_brush_order() {
        use sdf_core::{EditSession, Symmetry, Warp, model::LocalEdit, sculpt_document};
        let model = Model::from_json(r#"{"version":1,"parts":[
            {"id":"body","shape":"sphere","radius":0.55},
            {"id":"head","shape":"group","center":[0.5,0,0],"rotate":[0,0,22],"mirror":"x","blend":0.08,
              "parts":[{"id":"cheek","shape":"sphere","radius":0.4},
                       {"id":"nose","shape":"sphere","center":[0,0,0.32],"radius":0.18,"blend":0.04}]}
        ]}"#).unwrap();
        let mirror = Symmetry::new(1, Vec3::new(0.06, 0., 0.)).unwrap();
        let p = Vec3::new(0.11, 0.21, 0.22);
        let grab = Warp::grab(p, 0.43, Vec3::X * 0.14)
            .unwrap()
            .with_symmetry(mirror)
            .unwrap();
        let pinch = Warp::pinch(p, 0.34, Vec3::Y, 0.26).unwrap();
        let model = model
            .sculpted("cheek", &[LocalEdit::warp(grab)])
            .unwrap()
            .sculpted(
                "head",
                &[
                    LocalEdit::warp(pinch),
                    LocalEdit::dab(p, 0.16, EditOp::SmoothSubtract { k: 0.03 }, mirror),
                    LocalEdit::warp(grab),
                    LocalEdit::dab(
                        p + Vec3::Y * 0.15,
                        0.13,
                        EditOp::SmoothUnion { k: 0.06 },
                        mirror,
                    ),
                ],
            )
            .unwrap();
        let mut session = EditSession::from_edit_list(model.compile().unwrap());
        for world in [false, true] {
            if world {
                assert!(session.set_deformation(session.deformation().appended(grab)));
                session.add(
                    EditOp::SmoothUnion { k: 0.05 },
                    Node::mirrored_sphere(mirror, Vec3::new(0.56, 0.18, 0.28), 0.12),
                );
            }
            let doc = sculpt_document::SculptDocument {
                scene: "sculpt",
                model: Some(model.clone()),
                list: session.composed_list(),
            };
            for id in ["head", "body"] {
                let plan =
                    super::super::selection::plan_project_selection(&doc, id, 0.018, 0).unwrap();
                assert!(valid(&plan));
                let moved = transformed_part(&model, id, 1.);
                let poses = moved.part_poses(id, 0, None, None, 1.).unwrap();
                let oracle = sculpt_document::rebase(&model, &doc.list, &moved).unwrap();
                let area = Aabb::from_center_half(Vec3::ZERO, Vec3::new(1.6, 0.8, 0.6));
                let fixed = patch(&oracle, area).unwrap();
                for i in -32..=32 {
                    for j in -11..=11 {
                        let p = Vec3::new(
                            i as f64 * 0.05,
                            j as f64 * 0.05,
                            ((i + 2 * j) % 9) as f64 * 0.055,
                        );
                        let reference = oracle.eval(p).clamp(-WORLD_BAND, WORLD_BAND);
                        for w in [&plan, &fixed] {
                            let got = sample(w, &poses, p, 12).clamp(-WORLD_BAND, WORLD_BAND);
                            assert!(
                                (got - reference).abs() < 2e-5,
                                "{id} {p:?} {got} vs {reference}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn grabbed_model_preserves_map_groups_across_history_and_mirrors() {
        use sdf_core::{EditSession, Symmetry, Warp, sculpt_document};
        let model = Model::from_json(r#"{"version":1,"parts":[
            {"id":"body","shape":"sphere","radius":0.55},
            {"id":"ear","shape":"sphere","radius":0.24,"center":[0.52,0,0],"mirror":"x","blend":0.08}
        ]}"#).unwrap();
        let mut session = EditSession::from_edit_list(model.compile().unwrap());
        let sym = Symmetry::new(1, Vec3::new(0.08, 0., 0.)).unwrap();
        let center = Vec3::new(0.61, 0.12, 0.);
        session.add(
            EditOp::SmoothUnion { k: 0.06 },
            Node::mirrored_sphere(sym, center, 0.23),
        );
        let first = Warp::grab(center, 0.51, Vec3::Y * 0.19)
            .unwrap()
            .with_symmetry(sym)
            .unwrap();
        let state = session
            .deformation()
            .with_lattice_scale(2)
            .appended(first)
            .consolidated();
        assert!(session.set_deformation(state));
        session.add(
            EditOp::SmoothSubtract { k: 0.035 },
            Node::translate(center + Vec3::Y * 0.15, Node::sphere(0.14)),
        );
        let second = Warp::grab(center, 0.43, Vec3::X * 0.14).unwrap();
        let state = session.deformation().with_lattice_scale(2).appended(second);
        for state in [state.clone(), state.consolidated()] {
            let mut session = session.clone();
            assert!(session.set_deformation(state));
            session.add(EditOp::Union, Node::translate(center, Node::sphere(0.065)));
            let list = session.composed_list();
            let document = sculpt_document::encode_project("sculpt", &list, Some(&model)).unwrap();
            let doc = sculpt_document::decode(&document).unwrap();
            let mut w =
                super::super::selection::plan_project_selection(&doc, "ear", 0.018, 0).unwrap();
            assert!(valid(&w));
            let arena = w[2] as usize;
            let fields =
                crate::deform::record_addresses(bytemuck::cast_slice(&w[arena..])).unwrap();
            assert_eq!(fields.len(), 2, "model and first dab share the same field");
            assert!(f32::from_bits(w[51]) >= 0.15 && f32::from_bits(w[55]) < 1.);
            for x in [0.29, 0.66, 1.24] {
                let moved = model.patch(&[("ear.center.0".to_owned(), x)]).unwrap();
                let poses = moved.part_poses("ear", 0, None, None, 1.).unwrap();
                let oracle = sculpt_document::rebase(&model, &list, &moved).unwrap();
                for i in -36..=36 {
                    for j in -9..=20 {
                        let p = Vec3::new(i as f64 * 0.038, j as f64 * 0.028, 0.033);
                        let actual = sample(&w, &poses, p, 12).clamp(-0.25, 0.25);
                        let expected = oracle.eval(p).clamp(-0.25, 0.25);
                        assert!(
                            (actual - expected).abs() < 2e-5,
                            "{x} {p:?} {actual} vs {expected}"
                        );
                    }
                }
            }
            assert!(!valid(&w[..w.len() - 1]));
            w[arena + fields[0] as usize * 4] = bits(1e8);
            assert!(!valid(&w));
        }
    }

    #[test]
    fn sculpted_microphone_keeps_repeated_cutters_in_world_and_local_programs() {
        let model =
            Model::from_json(include_str!("../../../../web/models/microphone.json")).unwrap();
        let mut list = model.compile().unwrap();
        // Grab can be the first and only brush action. There is no suffix
        // of dabs to signal a change to the original model in this case.
        let mut session = sdf_core::EditSession::from_edit_list(list.clone());
        let grab = sdf_core::Warp::grab(Vec3::new(0.13, 1.1, 1.5), 0.6, Vec3::Y * 0.21).unwrap();
        assert!(session.set_deformation(session.deformation().appended(grab)));
        check_microphone(&model, session.composed_list());
        list.push(
            EditOp::SmoothUnion { k: 0.06 },
            Node::translate(Vec3::new(0.13, 1.1, 1.5), Node::sphere(0.21)),
        );
        list.push(
            EditOp::SmoothSubtract { k: 0.04 },
            Node::translate(Vec3::new(-0.2, 1.2, 1.5), Node::sphere(0.25)),
        );
        check_microphone(&model, list);
    }

    fn check_microphone(model: &Model, list: sdf_core::EditList) {
        let doc = sdf_core::sculpt_document::SculptDocument {
            scene: "sculpt",
            model: Some(model.clone()),
            list,
        };
        for id in ["gain_control", "front_and_back_even"] {
            let w =
                super::super::selection::plan_project_selection(&doc, id, 0.125 / 7., 0).unwrap();
            assert!(valid(&w), "{id} {} words", w.len());
            let moved = model.patch(&[(format!("{id}.center.0"), 0.17)]).unwrap();
            let poses = moved.part_poses(id, 0, None, None, 1.).unwrap();
            let reference = sdf_core::sculpt_document::rebase(model, &doc.list, &moved).unwrap();
            for i in -48..=48 {
                for j in -9..=9 {
                    let p = Vec3::new(i as f64 * 0.037, 1.16 + j as f64 * 0.089, 1.55);
                    let got = sample(&w, &poses, p, 12).clamp(-0.25, 0.25);
                    let expected = reference.eval(p).clamp(-0.25, 0.25);
                    assert!(
                        (got - expected).abs() < 2e-5,
                        "{id} {p:?} {got} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn world_dabs_match_rebased_model_through_a_shifted_mirror() {
        use sdf_core::{Symmetry, sculpt_document};
        let model = Model::from_json(r#"{"version":1,"parts":[
            {"id":"body","shape":"sphere","radius":0.85},
            {"id":"leg","shape":"sphere","radius":0.43,"center":[0.52,0,0],"mirror":"x","blend":0.16}
        ]}"#).unwrap();
        let mut list = model.compile().unwrap();
        let mirror = Symmetry::new(1, Vec3::new(0.16, 0., 0.)).unwrap();
        list.push(
            EditOp::SmoothUnion { k: 0.13 },
            Node::mirrored_sphere(mirror, Vec3::new(0.27, 0.82, 0.), 0.22),
        );
        list.push(
            EditOp::SmoothSubtract { k: 0.08 },
            Node::mirrored_sphere(mirror, Vec3::new(-0.56, 0.14, 0.), 0.23),
        );
        list.push(
            EditOp::Union,
            Node::translate(Vec3::new(-0.56, 0.16, 0.), Node::sphere(0.09)),
        );
        list.push(
            EditOp::Subtract,
            Node::translate(Vec3::new(0.13, 0.9, 0.), Node::sphere(0.11)),
        );
        let words = sculpt_document::encode_project("sculpt", &list, Some(&model)).unwrap();
        let doc = sculpt_document::decode(&words).unwrap();
        let w = super::super::selection::plan_project_selection(&doc, "leg", 0.018, 0).unwrap();
        assert!(valid(&w));
        for x in [-0.8, 0., 0.43, 1.16] {
            let moved = model.patch(&[("leg.center.0".to_owned(), x)]).unwrap();
            let poses = moved.part_poses("leg", 0, None, None, 1.).unwrap();
            let expected = sculpt_document::rebase(&model, &list, &moved).unwrap();
            for i in -32..=32 {
                for j in -5..=28 {
                    let p = Vec3::new(i as f64 * 0.05, j as f64 * 0.04, 0.03);
                    let a = sample(&w, &poses, p, 12).clamp(-0.25, 0.25);
                    let b = expected.eval(p).clamp(-0.25, 0.25);
                    assert!((a - b).abs() < 2e-5, "{x} {p:?} {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn overlapping_reflections_cut_only_their_own_branch() {
        let model = Model::from_json(
            r#"{"version":1,"parts":[
          {"id":"pair","shape":"group","mirror":"x","center":[0.4,0,0],"parts":[
            {"id":"body","shape":"sphere","radius":0.9},
            {"id":"cutter","shape":"sphere","radius":0.22,"op":"cut","blend":0.1}
          ]},
          {"id":"limit","shape":"sphere","radius":0.94,"op":"intersect","blend":0.18}
        ]}"#,
        )
        .unwrap();
        let w = plan(&model, "cutter", 0.018, &[]).unwrap();
        assert!(valid(&w));
        for x in [-0.28, -0.4, -0.8, 0.5, 4.] {
            let edited = model.patch(&[("cutter.center.0".to_owned(), x)]).unwrap();
            let poses = edited.part_poses("cutter", 0, None, None, 1.).unwrap();
            let reference = edited.compile().unwrap().to_node();
            for i in -120..=120 {
                let p = Vec3::new(i as f64 / 100., 0., 0.);
                let got = sample(&w, &poses, p, 12).clamp(-0.25, 0.25);
                assert!((got - reference.eval(p).clamp(-0.25, 0.25)).abs() < 2e-5);
            }
            // Global subtraction of both cutters would remove this point.
            if x == -0.28 {
                assert!(sample(&w, &poses, Vec3::new(0.12, 0., 0.), 12) < 0.);
            }
        }
    }

    #[test]
    fn reject_corrupt_or_recursive_programs() {
        let model = Model::from_json(include_str!("../../../../web/models/elephant.json")).unwrap();
        let mut w = plan(&model, "ear_cup", 0.018, &[]).unwrap();
        assert!(valid(&w));
        let table = w[23] as usize;
        let pc = w[table] as usize;
        let saved = w[pc + 1];
        w[pc + 1] = INSTANCE;
        assert!(!valid(&w));
        w[pc + 1] = saved;
        w[table] = u32::MAX;
        assert!(!valid(&w));
        assert!(!valid(&w[..HEADER]));
    }
}
