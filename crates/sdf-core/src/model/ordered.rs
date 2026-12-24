//! An editable operand can occur more than once, with different surrounding
//! operations in each reflected copy. Preserve the exact expression tree.
use super::*;

pub struct OrderedSelection {
    pub solid: Node,
    pub poses: Vec<Mat4>,
    pub expression: OrderedExpr,
}

pub enum OrderedExpr {
    Static(Node, Mat4),
    Instance(usize),
    Combine {
        op: EditOp,
        scale_radius: bool,
        left: Box<Self>,
        right: Box<Self>,
    },
}

impl OrderedExpr {
    fn combine(self, op: EditOp, right: Self, scale_radius: bool) -> Self {
        Self::Combine {
            op,
            scale_radius,
            left: Box::new(self),
            right: Box::new(right),
        }
    }
}

impl Model {
    pub fn ordered_selection(&self, id: &str) -> Option<OrderedSelection> {
        fn contains(p: &Part, id: &str) -> bool {
            p.id == id
                || matches!(&p.shape,Shape::Group{parts} if parts.iter().any(|c|contains(c,id)))
        }
        fn compile(
            parts: &[Part],
            id: &str,
            frame: Mat4,
            instance: &mut usize,
        ) -> Option<OrderedExpr> {
            let at = parts.iter().position(|p| contains(p, id))?;
            let part = &parts[at];
            let list = Builder::default().list(parts, 0, 1, 0).ok()?;
            let symmetry = reflections(&part.mirror).ok()?;
            let mut copies: Option<OrderedExpr> = None;
            // Keep the same depth-first order as Model::part_poses. A child
            // operation acts locally before the parent mirror is unioned.
            for mask in symmetry.reflections() {
                let item = if part.id == id {
                    let i = *instance;
                    *instance += 1;
                    OrderedExpr::Instance(i)
                } else {
                    let Shape::Group { parts } = &part.shape else {
                        return None;
                    };
                    let reflect = Mat4::from_scale(symmetry.reflect_vector(Vec3::ONE, mask));
                    let local = frame * reflect * part.pose().to_mat4();
                    let mut expr = compile(parts, id, local, instance)?;
                    for edit in &part.sculpt {
                        // An ancestor warp needs the complete model preview.
                        let (op, node) = edit.dab_node()?;
                        expr = expr.combine(op, OrderedExpr::Static(node, local), false);
                    }
                    expr
                };
                copies = Some(match copies {
                    None => item,
                    Some(first) => first.combine(EditOp::Union, item, false),
                });
            }
            let mut value = copies?;
            if at > 0 {
                let mut prefix = EditList::default();
                for edit in &list.edits()[..at] {
                    prefix.push(edit.op, edit.node.clone());
                }
                value = OrderedExpr::Static(prefix.to_node(), frame).combine(
                    list.edits()[at].op,
                    value,
                    part.id == id && part.blend > 0.,
                );
            }
            for edit in &list.edits()[at + 1..] {
                value = value.combine(
                    edit.op,
                    OrderedExpr::Static(edit.node.clone(), frame),
                    false,
                );
            }
            Some(value)
        }
        let (part, _) = self.frames(id)?;
        let poses = self.part_poses(id, 0, None, None, 1.)?;
        if poses.len() > 8 {
            return None;
        }
        let mut count = 0;
        let expression = compile(&self.parts, id, Mat4::IDENTITY, &mut count)?;
        if count != poses.len() {
            return None;
        }
        Some(OrderedSelection {
            solid: part.local_solid()?,
            poses,
            expression,
        })
    }
}
