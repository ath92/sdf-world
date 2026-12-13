//! A faceted hollow mesh and a procedural block carved with the same mesh asset.

use std::sync::OnceLock;

use crate::sampled_field::{SampledField, SparseField};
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
    Ok(edits_with(asset()?))
}

pub fn thin_dense(coarse: bool) -> Result<SampledField, SceneError> {
    static FINE: OnceLock<Result<SampledField, SceneError>> = OnceLock::new();
    static COARSE: OnceLock<Result<SampledField, SceneError>> = OnceLock::new();
    if coarse {
        COARSE.get_or_init(|| {
            SampledField::from_baked(17, 0.25, include_bytes!("mesh_csg/thin_housing_17.sdf8"))
        })
    } else {
        FINE.get_or_init(|| {
            SampledField::from_baked(33, 0.125, include_bytes!("mesh_csg/thin_housing_33.sdf8"))
        })
    }
    .clone()
}

pub fn thin_sparse(levels: std::ops::Range<usize>) -> Result<SampledField, SceneError> {
    static ASSET: OnceLock<Result<SparseField, SceneError>> = OnceLock::new();
    let data =
        ASSET.get_or_init(|| SparseField::from_bytes(include_bytes!("mesh_csg/thin_housing.sdfb")));
    let data = data.as_ref().map_err(Clone::clone)?;
    SampledField::from_sparse(data, levels)
}

pub fn edits_with(field: SampledField) -> EditList {
    let mesh = Node::Primitive(Primitive::SampledField(field));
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

    list
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Aabb;

    #[test]
    fn sparse_lods_match_dense_samples_and_bound_edit_reuse() {
        let matched = thin_sparse(1..3).unwrap();
        let fine = thin_sparse(0..3).unwrap();
        let normal = thin_dense(false).unwrap();
        assert_ne!(fine.identity(), thin_sparse(0..1).unwrap().identity());
        let coarse = thin_dense(true).unwrap();
        let tape = crate::compile(&Node::Primitive(Primitive::SampledField(matched))).unwrap();
        for z in -19..=19 {
            for y in -19..=19 {
                for x in -19..=19 {
                    // Incommensurate with the lattice, including page seams and exterior.
                    let p = Vec3::new(x as f64, y as f64, z as f64) * 0.13;
                    assert_eq!(matched.eval(p), normal.eval(p));
                    assert_eq!(tape.eval(p), normal.eval(p));
                    assert_eq!(matched.eval_for_spacing(p, 0.25), coarse.eval(p));
                }
            }
        }

        let thin_wall = Vec3::new(0.30, 0.0, 0.9375);
        assert!(fine.eval(thin_wall) < -0.02);
        assert!(normal.eval(thin_wall) > 0.0);
        assert!(coarse.eval(thin_wall) > 0.0);
        let list = EditList::new(Node::Primitive(Primitive::SampledField(fine)));
        let bounds = Aabb::from_center_half(thin_wall, Vec3::splat(0.001));
        let (lo, hi) = crate::bake::field_bounds(&list, &[0], &bounds, 2.0);
        let whole = crate::compile(&list.to_node()).unwrap();
        let axis = |i| crate::Interval::new(bounds.min[i], bounds.max[i]);
        let tape_bounds = whole.eval_interval([axis(0), axis(1), axis(2)]);
        for spacing in [0.0, 0.125, 0.25] {
            let value = fine.eval_for_spacing(thin_wall, spacing);
            assert!((lo..=hi).contains(&value));
            assert!(tape_bounds.contains(value));
        }
    }

    #[test]
    fn sparse_meshes_intersect_and_smooth_union() {
        let field = thin_sparse(0..3).unwrap();
        let mesh = Node::Primitive(Primitive::SampledField(field));
        let overlap = Node::intersection(vec![
            mesh.clone(),
            Node::translate(Vec3::new(0.16, 0.0, 0.0), mesh.clone()),
        ]);
        let tape = crate::compile(&overlap).unwrap();
        let shared_wall = Vec3::new(-0.10, 0.0, 0.9375);
        let one_wall = Vec3::new(-0.9375, 0.0, 0.0);
        assert!(mesh.eval(one_wall) < 0.0);
        assert!(overlap.eval(shared_wall) < 0.0);
        assert!(overlap.eval(one_wall) > 0.0);
        assert_eq!(tape.eval(shared_wall), overlap.eval(shared_wall));
        assert_eq!(tape.eval(one_wall), overlap.eval(one_wall));

        let point = Vec3::new(-1.0, 0.0, 0.0);
        let original = mesh.eval(point);
        let k = 0.12;
        let smooth = Node::smooth_union(mesh.clone(), mesh, k);
        assert!(original > 0.0);
        assert!(smooth.eval(point) < 0.0);
        assert!((smooth.eval(point) - (original - k / 4.0)).abs() < 1e-12);
    }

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
