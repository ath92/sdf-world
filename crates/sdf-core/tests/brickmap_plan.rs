use sdf_core::brickmap::{
    BRICK_GRID, BoxOccupancyProfile, BrickmapDomain, CellPlanner, EMPTY_SLOT, NODE_LEAF,
    TREE_NODE_COUNT, build_brickmap, plan_brickmap, plan_bricks_in_domain, plan_cells_in_domain,
};
use sdf_core::golden_scenes;

#[test]
fn box_occupancy_profile_counts_only_cells_inside_the_requested_slab() {
    let domain = BrickmapDomain::new(sdf_core::Vec3::splat(100.0), BRICK_GRID, 1.0).unwrap();
    let mut planner = CellPlanner::new(&sdf_core::Node::sphere(1.0), domain).unwrap();
    let min = [1, 1, 1];
    let max = [1, 8, 8];
    let unprofiled = planner.occupied_in_box(min, max).unwrap();
    let mut profile = BoxOccupancyProfile::default();
    let profiled = planner
        .occupied_in_box_with_profile(min, max, Some(&mut profile))
        .unwrap();
    assert_eq!(profiled, unprofiled);
    assert_eq!(profile.candidate_cells, 64);
    assert_eq!(profile.surviving_cells, 0);
    assert_eq!(profile.rejected_blocks, 1);
    assert_eq!(profile.large_rejected_blocks, 1);
    assert_eq!(profile.large_rejected_cells, 64);
}

#[test]
fn sphere_plan_allocates_compact_slots_and_tree() {
    let scene = sdf_core::Node::sphere(1.0);
    let (plan, tree) = plan_brickmap(&scene, BRICK_GRID).expect("plan");
    let capacity = (BRICK_GRID as usize).pow(3);

    assert_eq!(plan.grid(), BRICK_GRID);
    assert_eq!(plan.cells.len(), capacity);
    assert_eq!(plan.slots(), plan.brick_cells.len());
    assert!(plan.slots() > 0);
    assert!(plan.slots() <= capacity);
    assert_eq!(tree.nodes.len(), TREE_NODE_COUNT);
    assert!(!tree.root().aabb.is_empty());

    for (slot, &cell) in plan.brick_cells.iter().enumerate() {
        assert_eq!(plan.cells[cell as usize], slot as u32);
        let (x, y, z) = plan.cell_coords(cell);
        let round_trip = x + plan.grid() * (y + plan.grid() * z);
        assert_eq!(round_trip, cell);
    }

    let tree_slots: u32 = tree
        .nodes
        .iter()
        .filter(|node| node.flags & NODE_LEAF != 0)
        .map(|node| node.cell_mask.count_ones())
        .sum();
    assert_eq!(tree_slots as usize, plan.slots());
}

#[test]
fn root_aabb_contains_every_allocated_brick() {
    let scene = sdf_core::Node::sphere(1.0);
    let (plan, tree) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    let root = tree.root().aabb;
    for &cell in &plan.brick_cells {
        let brick = plan.brick_aabb(cell);
        assert!(
            root.min.x <= brick.min.x && root.min.y <= brick.min.y && root.min.z <= brick.min.z
        );
        assert!(
            root.max.x >= brick.max.x && root.max.y >= brick.max.y && root.max.z >= brick.max.z
        );
    }
}

#[test]
fn every_golden_scene_plans_without_errors() {
    for (name, scene) in golden_scenes() {
        let build = build_brickmap(&scene, BRICK_GRID).unwrap_or_else(|e| panic!("{name}: {e}"));
        let plan = &build.plan;
        assert!(plan.slots() > 0, "{name}: no bricks");
        assert!(plan.slots() <= plan.capacity(), "{name}: over capacity");
        assert_eq!(build.tree.nodes.len(), TREE_NODE_COUNT);
        assert!(!build.tree.root().aabb.is_empty(), "{name}: empty root");
        assert_eq!(build.tapes.brick_tapes.len(), plan.slots());
        for slot in 0..plan.slots() {
            let tape = build
                .tapes
                .tape_for_slot(slot as u32)
                .unwrap_or_else(|| panic!("{name}: slot {slot} has no pruned tape"));
            assert!(tape.instruction_count() > 0);
        }
    }
}

#[test]
fn plan_is_deterministic_and_handles_repeat() {
    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "repeat_lattice")
        .unwrap()
        .1;
    let (a, _) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    let (b, _) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    assert_eq!(a.cells, b.cells);
    assert_eq!(a.brick_cells, b.brick_cells);
    assert_eq!(a.candidate_count, b.candidate_count);
    assert!(a.slots() > 0);
}

#[test]
fn unsupported_grid_is_rejected() {
    let scene = sdf_core::Node::sphere(1.0);
    assert!(plan_brickmap(&scene, 32).is_err());
}

#[test]
fn empty_mask_slots_are_absent() {
    let scene = sdf_core::Node::sphere(1.0);
    let (plan, tree) = plan_brickmap(&scene, BRICK_GRID).unwrap();
    let mut recovered = vec![false; plan.capacity()];
    for node in tree.nodes.iter().filter(|n| n.flags & NODE_LEAF != 0) {
        let base = node.first_child;
        for bit in 0..64u32 {
            if node.cell_mask & (1u64 << bit) != 0 {
                let lx = bit & 3;
                let ly = (bit >> 2) & 3;
                let lz = (bit >> 4) & 3;
                let cell = base + lx + plan.grid() * (ly + plan.grid() * lz);
                recovered[cell as usize] = true;
                assert_ne!(plan.cells[cell as usize], EMPTY_SLOT);
            }
        }
    }
    assert_eq!(recovered.iter().filter(|v| **v).count(), plan.slots());
}

#[test]
fn deduplicated_pruned_tapes_reuse_shared_bricks() {
    let scene = golden_scenes()
        .into_iter()
        .find(|(name, _)| *name == "menger")
        .unwrap()
        .1;
    let build = build_brickmap(&scene, BRICK_GRID).unwrap();
    assert_eq!(build.tapes.brick_tapes.len(), build.plan.slots());
    assert!(build.tapes.unique_tapes() > 0);
    assert!(
        build.tapes.unique_tapes() < build.plan.slots(),
        "menger should share pruned tapes between bricks"
    );
    assert_eq!(
        build.tapes.total_instructions,
        build
            .tapes
            .tapes
            .iter()
            .map(|t| t.instruction_count())
            .sum::<usize>()
    );
    for slot in 0..build.plan.slots() {
        assert!(build.tapes.tape_for_slot(slot as u32).is_some());
    }
}

#[test]
fn per_cell_planning_matches_a_full_plan_in_any_order() {
    for (name, scene) in golden_scenes().into_iter().take(4) {
        let domain = BrickmapDomain::from_bounds(&scene.aabb(), BRICK_GRID)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let (plan, _, _) = plan_bricks_in_domain(&scene, domain).unwrap();

        let all: Vec<u32> = (0..domain.capacity() as u32).collect();
        let full = plan_cells_in_domain(&scene, domain, &all).unwrap();
        for (cell, &occupied) in plan.cells.iter().enumerate() {
            assert_eq!(
                full[cell],
                occupied != EMPTY_SLOT,
                "{name}: cell {cell} disagrees with the full plan"
            );
        }

        // A scattered subset must give each cell the same answer as the full
        // descent, independent of order.
        let subset: Vec<u32> = (0..domain.capacity() as u32)
            .filter(|cell| (cell.wrapping_mul(2_654_435_761) >> 7) % 5 == 0)
            .collect();
        let part = plan_cells_in_domain(&scene, domain, &subset).unwrap();
        for (&cell, &occupied) in subset.iter().zip(&part) {
            assert_eq!(occupied, full[cell as usize], "{name}: cell {cell}");
        }
    }
}

#[test]
fn signed_pages_keep_interior_and_exterior_distinct_without_extra_surface_slots() {
    use sdf_core::{Node, Vec3};
    let domain = BrickmapDomain::new(Vec3::splat(-3.2), BRICK_GRID, 0.1).unwrap();
    let scene = Node::difference(Node::sphere(2.), Node::sphere(0.7));
    let mut planner = CellPlanner::new(&scene, domain).unwrap();
    let (min, max) = ([9, 17, 14], [57, 51, 52]);
    let original = planner.occupied_in_box(min, max).unwrap();
    let (surface, inside) = planner.signed_cells_in_box(min, max).unwrap();
    assert_eq!(original, surface);
    let mut pages = vec![0; 64 * 64 * 64];
    for cell in surface {
        pages[cell as usize] = 1;
    }
    for cell in inside {
        assert_eq!(pages[cell as usize], 0);
        pages[cell as usize] = 2;
    }
    assert_eq!(pages[domain.index(32, 32, 32) as usize], 0);
    assert_eq!(pages[domain.index(43, 32, 32) as usize], 2);
    for (cell, page) in pages.into_iter().enumerate() {
        let (x, y, z) = domain.coords(cell as u32);
        if !(9..=57).contains(&x) || !(17..=51).contains(&y) || !(14..=52).contains(&z) {
            assert_eq!(page, 0);
        } else if page != 1 {
            let b = domain.brick_aabb(cell as u32);
            for p in [b.min, b.center(), b.max] {
                assert_eq!(scene.eval(p) < 0., page == 2, "{p:?}");
            }
        }
    }
}

#[test]
fn signed_bands_contain_off_surface_samples_and_leave_surface_queries_unchanged() {
    use sdf_core::{Node, Vec3};
    let domain = BrickmapDomain::new(Vec3::splat(-3.2), BRICK_GRID, 0.1).unwrap();
    let scene = Node::sphere(1.);
    let mut planner = CellPlanner::new(&scene, domain).unwrap();
    let initial = planner.signed_cells_in_box([0; 3], [63; 3]).unwrap();
    for band in [[-0.42, 0.02], [-0.02, 0.42]] {
        let (samples, interior) = planner.signed_band_in_box([0; 3], [63; 3], band).unwrap();
        assert!(samples.len() > initial.0.len());
        let mut pages = vec![0; domain.capacity() as usize];
        for i in samples {
            pages[i as usize] = 1;
        }
        for i in interior {
            assert_eq!(pages[i as usize], 0);
            pages[i as usize] = 2;
        }
        for (i, page) in pages.into_iter().enumerate() {
            if page == 1 {
                continue;
            }
            let bounds = domain.brick_aabb(i as u32);
            for p in [bounds.min, bounds.max, bounds.center()] {
                let d = scene.eval(p);
                assert!(if page == 0 { d > band[1] } else { d < band[0] });
            }
        }
        assert_eq!(
            planner.signed_cells_in_box([0; 3], [63; 3]).unwrap(),
            initial
        );
    }
}
