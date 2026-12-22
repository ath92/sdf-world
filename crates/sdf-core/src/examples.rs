//! Example scenes that demonstrate authoring idioms.
//!
//! These are deliberately **not** part of [`crate::golden_scenes`]: the golden
//! set is frozen so its committed hashes and performance baselines stay valid.
//! Examples exist to show off an op and to compare representations, e.g. the
//! same sponge as 400 literal cubes versus one periodic repeat.

use std::sync::OnceLock;

use crate::large_world::CameraPose;
use crate::material::MaterialRegion;
use crate::math::Vec3;
use crate::scene::Node;

mod cake_world;
mod materials;
pub mod mesh_csg;
mod sculpt;
mod sculpt_examples;
pub mod three_uprights;

pub use cake_world::{
    CLIPMAP_EXTENT as CAKE_WORLD_CLIPMAP_EXTENT, FLY_SPEED as CAKE_WORLD_FLY_SPEED,
    NAME as CAKE_WORLD_NAME, STREAM_BASE_EXTENT as CAKE_WORLD_STREAM_BASE_EXTENT,
    STREAM_LEVELS as CAKE_WORLD_STREAM_LEVELS,
};
pub use materials::{
    NAME as MATERIAL_SHOWCASE_NAME, POSE as MATERIAL_SHOWCASE_POSE, material_showcase,
};
pub use sculpt::{
    CLAY as SCULPT_CLAY, FOCUS_BIAS as SCULPT_FOCUS_BIAS, NAME as SCULPT_NAME,
    RADIUS as SCULPT_RADIUS, SCALE as SCULPT_SCALE,
    STREAM_BASE_EXTENT as SCULPT_STREAM_BASE_EXTENT, STREAM_LEVELS as SCULPT_STREAM_LEVELS,
};

pub use sculpt_examples::{SCULPT_EXAMPLE_SCALE, SCULPT_EXAMPLES, SculptExample, sculpt_example};

fn cake_world() -> &'static (Node, Vec<MaterialRegion>) {
    static CAKE: OnceLock<(Node, Vec<MaterialRegion>)> = OnceLock::new();
    CAKE.get_or_init(cake_world::cake_world)
}

fn sculpt() -> &'static (Node, Vec<MaterialRegion>) {
    static SCULPT: OnceLock<(Node, Vec<MaterialRegion>)> = OnceLock::new();
    SCULPT.get_or_init(sculpt::sculpt)
}

fn three_uprights() -> &'static (Node, Vec<MaterialRegion>) {
    static ATRIUM: OnceLock<(Node, Vec<MaterialRegion>)> = OnceLock::new();
    ATRIUM.get_or_init(three_uprights::build)
}

/// World-space colours authored for a named example.
pub fn example_materials(name: &str) -> &'static [MaterialRegion] {
    match name {
        CAKE_WORLD_NAME => &cake_world().1,
        SCULPT_NAME => &sculpt().1,
        three_uprights::NAME => &three_uprights().1,
        _ => &[],
    }
}

/// An example's authored opening camera, if one is specified.
pub fn example_pose(name: &str) -> Option<CameraPose> {
    if let Some(example) = sculpt_example(name) {
        return Some(example.pose);
    }
    match name {
        CAKE_WORLD_NAME => Some(cake_world::POSE),
        SCULPT_NAME => Some(sculpt::POSE),
        three_uprights::NAME => {
            let landing = &three_uprights::LANDINGS[0];
            Some(CameraPose {
                name: landing.name,
                eye: landing.eye(),
                target: landing.target,
            })
        }
        _ => None,
    }
}

/// An example's spawn camera for walking, if one is specified.
pub fn example_walk_pose(name: &str) -> Option<CameraPose> {
    match name {
        CAKE_WORLD_NAME => Some(cake_world::WALK_POSE),
        _ => None,
    }
}

/// Level-`level` Menger sponge built from a periodic repeat.
///
/// `M_0` is a cube. Each level tiles the previous sponge on a 3³ lattice at
/// 1/3 scale and subtracts the same three orthogonal tunnels, which removes the
/// centre cell and the six face-centre cells of that lattice:
///
/// ```text
/// M_n = cube ∩ (tile_{size/3}(M_{n-1} / 3) − cross)
/// ```
///
/// The tiled copies beyond the cube are clipped by the intersection, so the
/// result is the usual sponge: the same set as [`crate::menger_sponge`], but a
/// few hundred tape instructions instead of one entry per cube (16,306 at
/// level 2).
pub fn menger_mod(level: u32, size: f64) -> Node {
    assert!(size > 0.0, "menger size must be positive");
    let half = size * 0.5;
    let cube = || Node::cuboid(Vec3::splat(half));
    let cross = menger_cross(size);

    let mut sponge = cube();
    for _ in 0..level {
        // Shrink the previous sponge into one cell and tile it over the 3×3×3
        // lattice; the cross then opens the centre and face-centre cells.
        let cell = Node::scale_exact(1.0 / 3.0, sponge);
        let tiled = Node::repeat_mod(Vec3::splat(size / 3.0), cell);
        sponge = Node::intersection(vec![cube(), Node::difference(tiled, cross.clone())]);
    }
    sponge
}

/// The three orthogonal square tunnels every Menger level removes.
///
/// A tunnel is the intersection of two slabs (`|x| ≤ w` and `|y| ≤ w`), i.e.
/// `max(|x| - w, |y| - w)`, unbounded along its own axis. The union of the three
/// tunnels is exactly the set where at least two coordinates are within `w`.
/// Slabs keep this to a handful of instructions; the same shape built from six
/// cuboids costs ~200.
fn menger_cross(size: f64) -> Node {
    let w = size / 6.0;
    let slab_x = Node::slab(0, w);
    let slab_y = Node::slab(1, w);
    let slab_z = Node::slab(2, w);

    Node::union(vec![
        // Tunnels along z, x and y.
        Node::intersection(vec![slab_x.clone(), slab_y.clone()]),
        Node::intersection(vec![slab_y, slab_z.clone()]),
        Node::intersection(vec![slab_z, slab_x]),
    ])
}

/// Example scenes, named for `--scene example:<name>` and the viewer catalog.
pub fn example_scenes() -> Vec<(&'static str, Node)> {
    let mut scenes = vec![
        (
            "menger_mod2",
            // Same sponge as `golden:menger2` (400 cubes).
            menger_mod(2, 1.85),
        ),
        (
            "menger_mod3",
            // 8000 cubes in the literal formulation; still a tiny tape here.
            menger_mod(3, 1.85),
        ),
        (CAKE_WORLD_NAME, cake_world().0.clone()),
        (SCULPT_NAME, sculpt().0.clone()),
        (three_uprights::NAME, three_uprights().0.clone()),
    ];
    scenes.extend(
        SCULPT_EXAMPLES
            .iter()
            .map(|example| (example.name, (example.build)().to_node())),
    );
    scenes
}
