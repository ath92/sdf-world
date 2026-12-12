//! A faceted hollow mesh and a procedural block carved with the same mesh asset.

use std::sync::OnceLock;

use crate::sampled_field::SampledField;
use crate::{EditList, EditOp, Node, Primitive, SceneError, Vec3};

pub const SHELL: Vec3 = Vec3::new(-1.85, 1.10, 0.0);
pub const BLOCK: Vec3 = Vec3::new(1.85, 1.36, -0.45);
const CUTTER: Vec3 = Vec3::new(1.85, 1.40, 0.36);

fn asset() -> Result<SampledField, SceneError> {
    static ASSET: OnceLock<Result<SampledField, SceneError>> = OnceLock::new();
    ASSET
        .get_or_init(|| {
            SampledField::from_baked(33, 0.125, include_bytes!("mesh_csg/hollow_shell.sdf8"))
        })
        .clone()
}

pub fn edits() -> Result<EditList, SceneError> {
    let mesh = Node::Primitive(Primitive::SampledField(asset()?));
    let mut list = EditList::new(Node::translate(
        Vec3::new(0.0, -0.18, 0.0),
        Node::rounded_box(Vec3::new(4.05, 0.18, 2.45), 0.06),
    ));
    let block = Node::translate(BLOCK, Node::rounded_box(Vec3::new(1.52, 1.36, 0.65), 0.06));
    list.push(
        EditOp::Union,
        Node::difference(block, Node::translate(CUTTER, mesh.clone())),
    );
    list.push(EditOp::Union, Node::translate(SHELL, mesh));

    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Aabb;

    #[test]
    fn baked_shell_and_both_cuts_have_the_expected_sign() {
        let field = asset().unwrap();
        let shell_wall = Vec3::new(0.0, 0.5, 1.18);
        let cavity = Vec3::new(0.0, 0.5, 0.85);
        assert!(field.eval(shell_wall) < -0.07);
        assert!(field.eval(cavity) > 0.04);
        assert!(field.eval(Vec3::new(0.0, 0.5, 1.6)) > 0.2);

        let mut list = edits().unwrap();
        let node = list.to_node();
        let tape = crate::compile(&node).unwrap();
        // Slice the foreground face of the procedural block. Subtracting the
        // shell leaves the island where the cutter's cavity crosses the block.
        let groove = Vec3::new(BLOCK.x + 1.18, CUTTER.y + 0.5, 0.1);
        let island = Vec3::new(BLOCK.x, groove.y, groove.z);
        let wall = SHELL + shell_wall;
        for (point, solid) in [
            (wall, true),
            (SHELL + cavity, false),
            (groove, false),
            (island, true),
        ] {
            let value = node.eval(point);
            assert_eq!(value < 0.0, solid, "{point:?}: {value}");
            assert_eq!(value, tape.eval(point), "{point:?}");
            let bounds = Aabb::from_center_half(point, Vec3::splat(0.02));
            assert!(node.interval(&bounds).contains(value));
        }

        list.push(EditOp::Subtract, Node::translate(wall, Node::sphere(0.65)));
        let cut = list.to_node();
        assert!(cut.eval(wall) > 0.0);
        assert!(cut.eval(wall + Vec3::new(0.0, 0.0, -0.3)) > 0.0);
        assert!(cut.eval(SHELL + Vec3::new(0.0, 0.5, -1.18)) < 0.0);
    }
}
