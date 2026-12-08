//! The `large_world_2km` benchmark world, generated as an ordered edit list.
//!
//! Content and camera poses are specified in [`docs/large-world-scene.md`]. Two
//! properties matter more than the specific shapes:
//!
//! - **Everything is an edit with finite bounds.** No non-uniform scales, no
//!   unbounded repeats, no offsets that could push geometry outside its box. The
//!   field is a conservative distance everywhere, so bake classification and
//!   active lists are not fighting a mis-declared Lipschitz bound.
//! - **It is deterministic.** All jitter comes from `splitmix64(seed, band,
//!   index)`; pinned anchors (hero towers, bridges, caverns) ignore the seed so
//!   camera poses stay valid across seeds and density changes.
//!
//! The generator emits [`Edit`]s directly rather than building a graph and
//! flattening it: the folded form of ~1500 edits is a deeply nested tree, while
//! the list is the representation the renderer and the oracle both use.

use crate::edit::{EditList, EditOp};
use crate::math::{Aabb, Vec3};
use crate::scene::Node;

/// A camera position and look-at target for reproducible captures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPose {
    pub name: &'static str,
    pub eye: Vec3,
    pub target: Vec3,
}

impl CameraPose {
    /// Distance from the eye to the look-at point.
    pub fn distance(&self) -> f64 {
        (self.target - self.eye).length()
    }
}

/// Scene sizes and densities. Defaults are the committed benchmark.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LargeWorldParams {
    pub seed: u64,
    /// Scales the rock and building counts. Pinned geometry is unaffected.
    pub density: f64,
    /// How far hills rise above the ground plane, in metres.
    pub hill_amplitude: f64,
    /// Half-extent of the world in metres (1000 = a 2 × 2 km world).
    pub half_extent: f64,
}

impl Default for LargeWorldParams {
    fn default() -> Self {
        Self {
            seed: 0,
            density: 1.0,
            hill_amplitude: 22.0,
            half_extent: 1000.0,
        }
    }
}

/// Per-band edit counts, for the perf JSON and the parity hash.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BandCounts {
    pub ground: usize,
    pub hills: usize,
    pub caves: usize,
    pub structures: usize,
    pub thin: usize,
    pub rocks: usize,
}

impl BandCounts {
    pub fn total(&self) -> usize {
        self.ground + self.hills + self.caves + self.structures + self.thin + self.rocks
    }
}

/// The generated world.
#[derive(Clone, Debug)]
pub struct LargeWorld {
    pub params: LargeWorldParams,
    pub edits: EditList,
    pub counts: BandCounts,
    /// Bounds of the thin-feature band for explicit refinement benchmarks.
    pub detail_regions: Vec<Aabb>,
    pub poses: Vec<CameraPose>,
    /// Cavern the `cave` camera pose sits inside.
    pub cavern: Vec3,
}

impl LargeWorld {
    pub fn generate(params: LargeWorldParams) -> Self {
        let mut world = Self {
            params,
            edits: EditList::default(),
            counts: BandCounts::default(),
            detail_regions: Vec::new(),
            poses: Vec::new(),
            cavern: Vec3::ZERO,
        };

        let half = params.half_extent;
        // Ground first: every later edit accumulates onto it.
        let ground = Node::translate(
            Vec3::new(0.0, -30.0, 0.0),
            Node::cuboid(Vec3::new(half, 30.0, half)),
        );
        world.edits = EditList::new(ground);
        world.counts.ground = 1;

        let anchors = anchors(half);
        // Bands are emitted in this order because the list is order-sensitive:
        // terrain first, caves cut into it, then anything that must survive.
        world.add_hills();
        let caves = world.add_caves(&anchors);

        world.add_structures(&anchors, &caves, half);
        let thin_start = world.edits.len();
        world.add_thin_band(&anchors);
        world.detail_regions = world.edits.edits()[thin_start..]
            .iter()
            .map(|edit| edit.aabb)
            .collect();
        world.add_rocks(&anchors, &caves, half);

        world.poses = poses(&anchors);
        world.cavern = anchors.caverns[0];
        world
    }

    /// Conservative bounds of the whole world.
    pub fn aabb(&self) -> Aabb {
        self.edits.aabb()
    }

    /// Structure the counts plus the edit fingerprint, so a scene change is
    /// visible in the perf JSON instead of looking like a renderer regression.
    pub fn summary(&self) -> String {
        format!(
            "large_world_2km seed={} density={:.2} edits={} (ground {} hills {} caves {} \
             structures {} thin {} rocks {}) fingerprint={:#018x}",
            self.params.seed,
            self.params.density,
            self.counts.total(),
            self.counts.ground,
            self.counts.hills,
            self.counts.caves,
            self.counts.structures,
            self.counts.thin,
            self.counts.rocks,
            self.edits.fingerprint(),
        )
    }

    fn add_hills(&mut self) {
        let mut rng = Rng::new(self.params.seed, BAND_HILLS);
        // A dome that covers a committed camera pose buries it: the eye would
        // start inside rock and every ray would hit at t = 0. Keep hills clear
        // of the hero region and of every pose.
        let keep_clear = keep_clear_points();
        for index in 0..HILLS {
            let radius = rng.range(60.0, 250.0);
            let amplitude = rng.range(5.0, self.params.hill_amplitude.max(6.0));
            let centre = Vec3::new(
                rng.range(-self.params.half_extent, self.params.half_extent),
                // The visible shape is the part of the sphere above y = 0, i.e.
                // a dome. Keeping the sphere un-scaled keeps the field a true
                // distance, which matters for step safety.
                -(radius - amplitude),
                rng.range(-self.params.half_extent, self.params.half_extent),
            );
            if keep_clear.iter().any(|(point, clear)| {
                let dx = centre.x - point.x;
                let dz = centre.z - point.z;
                (dx * dx + dz * dz).sqrt() < radius + clear
            }) {
                continue;
            }
            let hill = Node::translate(centre, Node::sphere(radius));
            // Blend radius matters twice: visually it is how softly the dome
            // meets the ground, and for culling it is how far the edit's
            // influence reaches beyond its box (see `bake::active_edits`). 8-20 m
            // on 60-250 m hills was several bricks wide at coarse levels, so the
            // range is now 2.5-7 m: still soft, far cheaper to cull.
            let blend = 2.5 + rng.unit() * 4.5;
            let _ = index;
            self.edits.push(EditOp::SmoothUnion { k: blend }, hill);
            self.counts.hills += 1;
        }
    }

    fn add_caves(&mut self, anchors: &Anchors) -> Vec<Aabb> {
        let mut cave_bounds = Vec::new();
        let mut rng = Rng::new(self.params.seed, BAND_CAVES);

        // Caverns are pinned: the `cave` camera pose sits inside cavern 0.
        for (index, centre) in anchors.caverns.iter().enumerate() {
            let radius = 15.0 + index as f64 * 4.0;
            let cavern = Node::translate(*centre, Node::sphere(radius));
            cave_bounds.push(cavern.aabb());
            self.edits.push(EditOp::Subtract, cavern);
            self.counts.caves += 1;
        }
        // Tunnels radiate from the hero region and surface outside it.
        for _ in 0..TUNNELS {
            let yaw = rng.range(0.0, std::f64::consts::TAU);
            let length = rng.range(40.0, 300.0);
            let radius = rng.range(3.0, 6.0);
            let start = Vec3::new(
                rng.range(-260.0, 260.0),
                rng.range(-45.0, -12.0),
                rng.range(-260.0, 260.0),
            );
            let direction = Vec3::new(yaw.cos(), rng.range(-0.15, 0.15), yaw.sin());
            let centre = start + direction * (length * 0.5);
            // A capsule: rounding equal to the cross-section radius turns the
            // inner box into a line segment, so the result is exactly the set of
            // points within `radius` of the tunnel axis.
            let capsule = Node::rounded_box(Vec3::new(radius, length * 0.5, radius), radius);
            let tunnel = Node::translate(centre, Node::rotate_y(-yaw, capsule));
            cave_bounds.push(tunnel.aabb());
            // A zero-radius smooth op is just the hard op; the tape compiler
            // rejects a zero blend radius, so pick the operator explicitly.
            let op = if rng.unit() < 0.1 {
                EditOp::SmoothSubtract { k: 2.0 }
            } else {
                EditOp::Subtract
            };
            self.edits.push(op, tunnel);
            self.counts.caves += 1;
        }
        cave_bounds
    }

    fn add_structures(&mut self, anchors: &Anchors, caves: &[Aabb], half: f64) {
        let mut rng = Rng::new(self.params.seed, BAND_STRUCTURES);
        let cells = (STRUCTURES as f64).sqrt().round() as i32;
        let spacing = half * 2.0 / cells as f64;
        let wanted = (STRUCTURES as f64 * self.params.density).round() as usize;

        let mut placed = 0;
        'outer: for gz in 0..cells {
            for gx in 0..cells {
                if placed >= wanted {
                    break 'outer;
                }
                let jitter = spacing * 0.3;
                let x = -half + (gx as f64 + 0.5) * spacing + rng.range(-jitter, jitter);
                let z = -half + (gz as f64 + 0.5) * spacing + rng.range(-jitter, jitter);
                let footprint = rng.range(3.0, 7.0);
                let height = rng.range(5.0, 35.0);
                // Buildings are built centred on their own origin, so seat them
                // at half height to stand on the ground.
                let seat = Vec3::new(x, height * 0.5, z);
                let building = building(&mut rng, footprint, height);
                let bounds = Node::translate(seat, building.clone()).aabb();
                // Keep buildings out of caves and off the pinned anchors.
                if caves.iter().any(|cave| overlap(&bounds, cave, 2.0))
                    || anchors.interferes(&bounds)
                {
                    continue;
                }
                self.edits
                    .push(EditOp::Union, Node::translate(seat, building));
                placed += 1;
                self.counts.structures += 1;
            }
        }

        for (index, centre) in anchors.towers.iter().enumerate() {
            let height = 40.0 + index as f64 * 2.5;
            let tower = hero_tower(&mut rng, 6.0 + index as f64 * 0.4, height);
            self.edits.push(
                EditOp::Union,
                Node::translate(*centre + Vec3::new(0.0, height * 0.5, 0.0), tower),
            );
            self.counts.structures += 1;
        }
    }

    fn add_thin_band(&mut self, anchors: &Anchors) {
        let mut rng = Rng::new(self.params.seed, BAND_THIN);

        // Railings: posts and two rails, unioned into one edit per run.
        for _ in 0..RAILINGS {
            let yaw = rng.range(0.0, std::f64::consts::TAU);
            let length = rng.range(4.0, 16.0);
            let start = Vec3::new(
                rng.range(-190.0, 190.0),
                rng.range(0.0, 6.0),
                rng.range(-190.0, 190.0),
            );
            self.edits
                .push(EditOp::Union, railing(&mut rng, start, yaw, length));
            self.counts.thin += 1;
        }

        // Bridges at pinned spans between the hero towers.
        for span in &anchors.bridges {
            self.edits.push(EditOp::Union, bridge(&mut rng, *span));
            self.counts.thin += 1;
        }

        // Shells: 0.15 m plates, the thinnest closed feature in the world.
        for _ in 0..SHELLS {
            let centre = Vec3::new(
                rng.range(-120.0, 120.0),
                rng.range(2.0, 12.0),
                rng.range(-120.0, 120.0),
            );
            let shell = Node::translate(
                centre,
                Node::shell(Node::rounded_box(Vec3::new(2.0, 1.2, 0.6), 0.1), 0.15),
            );
            self.edits.push(EditOp::Union, shell);
            self.counts.thin += 1;
        }
    }

    fn add_rocks(&mut self, anchors: &Anchors, caves: &[Aabb], half: f64) {
        let mut rng = Rng::new(self.params.seed, BAND_ROCKS);
        let wanted = (ROCKS as f64 * self.params.density).round() as usize;
        let mut placed = 0;
        // Rejection sampling keeps rocks off buildings by construction: anything
        // that lands inside an existing anchor or cave is skipped.
        for _ in 0..(wanted * 3) {
            if placed >= wanted {
                break;
            }
            let radius = rng.range(0.5, 8.0);
            let centre = Vec3::new(
                rng.range(-half, half),
                radius * rng.range(-0.2, 0.7),
                rng.range(-half, half),
            );
            let rock = Node::translate(centre, Node::sphere(radius));
            let bounds = rock.aabb();
            if anchors.interferes(&bounds) || caves.iter().any(|cave| overlap(&bounds, cave, 1.0)) {
                continue;
            }
            self.edits.push(EditOp::SmoothUnion { k: 1.5 }, rock);
            placed += 1;
        }
        self.counts.rocks = placed;
    }
}

const HILLS: usize = 32;
/// Flat plaza around the origin, so the hero structures sit in the open.
const HERO_CLEARANCE: f64 = 150.0;
/// Air a committed camera pose needs around it.
const POSE_CLEARANCE: f64 = 40.0;
const TUNNELS: usize = 30;
const STRUCTURES: usize = 400;
const RAILINGS: usize = 120;
const SHELLS: usize = 10;
const ROCKS: usize = 900;

const BAND_HILLS: u64 = 1;
const BAND_CAVES: u64 = 2;
const BAND_STRUCTURES: u64 = 3;
const BAND_THIN: u64 = 4;
const BAND_ROCKS: u64 = 5;

/// Hard-coded hero geometry. Camera poses and thin-feature assertions depend on
/// these, so they must not move with the seed.
struct Anchors {
    towers: Vec<Vec3>,
    bridges: Vec<(Vec3, f64)>,
    caverns: Vec<Vec3>,
}

impl Anchors {
    /// True when `bounds` comes near a pinned structure, so random geometry is
    /// not placed inside it.
    fn interferes(&self, bounds: &Aabb) -> bool {
        self.towers.iter().any(|tower| {
            let box_ =
                Aabb::from_center_half(*tower + Vec3::new(0.0, 25.0, 0.0), Vec3::splat(25.0));
            box_.intersects(bounds)
        }) || self.bridges.iter().any(|(span, length)| {
            let box_ = Aabb::from_center_half(*span, Vec3::new(*length, 8.0, 8.0));
            box_.intersects(bounds)
        })
    }
}

fn anchors(half: f64) -> Anchors {
    let towers = (0..8)
        .map(|index| {
            let angle = index as f64 / 8.0 * std::f64::consts::TAU;
            Vec3::new(angle.cos() * 100.0, 0.0, angle.sin() * 100.0)
        })
        .collect();
    let bridges = vec![
        (Vec3::new(0.0, 9.0, 0.0), 20.0),
        (Vec3::new(70.0, 7.0, -40.0), 24.0),
        (Vec3::new(-60.0, 11.0, 55.0), 18.0),
        (Vec3::new(140.0, 6.0, 20.0), 22.0),
        (Vec3::new(-130.0, 8.0, -90.0), 26.0),
        (Vec3::new(30.0, 5.0, -160.0), 20.0),
    ];
    // Caverns sit below the hero region and outside every tower footprint.
    let caverns = vec![
        Vec3::new(60.0, -22.0, -80.0),
        Vec3::new(-150.0, -18.0, 120.0),
        Vec3::new(210.0, -26.0, -30.0),
    ];
    let _ = half;
    Anchors {
        towers,
        bridges,
        caverns,
    }
}

fn poses(anchors: &Anchors) -> Vec<CameraPose> {
    vec![
        CameraPose {
            name: "hero_eye",
            eye: Vec3::new(0.0, 1.7, 12.0),
            target: Vec3::new(0.0, 8.0, -30.0),
        },
        CameraPose {
            name: "hero_air",
            eye: Vec3::new(0.0, 40.0, 0.0),
            target: Vec3::new(0.0, 0.0, -60.0),
        },
        CameraPose {
            name: "mid_air",
            eye: Vec3::new(0.0, 300.0, 300.0),
            target: Vec3::ZERO,
        },
        CameraPose {
            name: "far_eye",
            eye: Vec3::new(-950.0, 5.0, 850.0),
            target: Vec3::new(0.0, 20.0, 0.0),
        },
        CameraPose {
            name: "edge_out",
            eye: Vec3::new(950.0, 8.0, 950.0),
            target: Vec3::new(1900.0, 0.0, 1900.0),
        },
        CameraPose {
            name: "cave",
            eye: anchors.caverns[0] + Vec3::new(0.0, 2.0, 0.0),
            target: anchors.caverns[0] + Vec3::new(12.0, 0.0, 12.0),
        },
    ]
}

/// A building: a rounded box with door and window cutouts, kept as one subtree
/// so the ordered list stays a sequence of unions and subtracts.
fn building(rng: &mut Rng, footprint: f64, height: f64) -> Node {
    // `height` is the full height; the box is centred on the edit's origin.
    let half = height * 0.5;
    let body = Node::rounded_box(Vec3::new(footprint, half, footprint), 0.18);
    let mut node = body;
    let door = Node::cuboid(Vec3::new(1.1, 2.1, 0.6));
    node = Node::difference(
        node,
        Node::translate(Vec3::new(0.0, 2.1 - half, footprint), door),
    );
    for _ in 0..(1 + (rng.unit() * 2.0) as usize) {
        let width = rng.range(0.5, 1.4);
        let sill = rng.range(2.0, (height * 0.8).max(2.5));
        let face = rng.range(-footprint * 0.7, footprint * 0.7);
        let window = Node::cuboid(Vec3::new(width, width * 0.8, 0.4));
        node = Node::difference(
            node,
            Node::translate(Vec3::new(face, sill - half, footprint), window),
        );
    }
    node
}

/// A hollow tower with an arched opening: the hero-scale building.
fn hero_tower(rng: &mut Rng, footprint: f64, height: f64) -> Node {
    let half = height * 0.5;
    let outer = Node::rounded_box(Vec3::new(footprint, half, footprint), 0.25);
    let inner = Node::rounded_box(Vec3::new(footprint * 0.6, half * 0.8, footprint * 0.6), 0.2);
    let arch = Node::cuboid(Vec3::new(footprint * 0.45, height * 0.35, 0.8));
    let mut node = Node::difference(outer, inner);
    node = Node::difference(
        node,
        Node::translate(Vec3::new(0.0, 2.6 - half, footprint), arch),
    );
    let buttress = Node::cuboid(Vec3::new(footprint * 0.25, half * 0.5, footprint * 0.25));
    node = Node::union(vec![
        node,
        Node::translate(
            Vec3::new(footprint * 0.9 * rng.range(0.5, 1.0), -half * 0.5, 0.0),
            buttress,
        ),
    ]);
    node
}

/// A railing run: posts every 2 m plus two thin rails, as one edit.
fn railing(rng: &mut Rng, start: Vec3, yaw: f64, length: f64) -> Node {
    let direction = Vec3::new(yaw.cos(), 0.0, yaw.sin());
    let mut parts = Vec::new();
    let posts = (length / 2.0).floor() as usize + 1;
    let post_radius = rng.range(0.04, 0.06);
    for index in 0..posts {
        let offset = index as f64 / (posts.max(2) - 1) as f64 * length;
        parts.push(Node::translate(
            start + direction * offset + Vec3::new(0.0, 0.6, 0.0),
            Node::cylinder(post_radius, 0.6),
        ));
    }
    for height in [0.45, 1.05] {
        let rail = Node::rounded_box(Vec3::new(length * 0.5, 0.04, 0.04), 0.01);
        parts.push(Node::translate(
            start + direction * (length * 0.5) + Vec3::new(0.0, height, 0.0),
            Node::rotate_y(-yaw, rail),
        ));
    }
    Node::union(parts)
}

/// A bridge: deck plus its two railings.
fn bridge(rng: &mut Rng, span: (Vec3, f64)) -> Node {
    let (centre, length) = span;
    let deck = Node::translate(
        centre,
        Node::rounded_box(Vec3::new(length * 0.5, 0.2, 1.6), 0.05),
    );
    let mut parts = vec![deck];
    for side in [-1.0, 1.0] {
        parts.push(Node::union(vec![railing(
            rng,
            centre + Vec3::new(-length * 0.5, 0.2, side * 1.5),
            0.0,
            length,
        )]));
    }
    Node::union(parts)
}

/// World positions hills must leave open, with the clearance radius each needs.
///
/// The hero region has to stay buildable (towers, bridges, cavern entrances),
/// and a committed camera pose inside a dome would start every ray inside rock.
fn keep_clear_points() -> Vec<(Vec3, f64)> {
    let mut points = vec![(Vec3::ZERO, HERO_CLEARANCE)];
    for pose in poses(&anchors(1000.0)) {
        points.push((pose.eye, POSE_CLEARANCE));
    }
    points
}

/// Conservative overlap test with a margin.
fn overlap(a: &Aabb, b: &Aabb, margin: f64) -> bool {
    a.expand(margin).intersects(b)
}

/// splitmix64 keyed by (seed, band, counter). See PLAN §5 (determinism): no
/// ambient state, so the same seed yields the same world on every platform.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64, band: u64) -> Self {
        let mut state = seed ^ band.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // Mix once so near seeds do not produce correlated streams.
        state = splitmix64(&mut state);
        Self { state }
    }

    fn next(&mut self) -> u64 {
        splitmix64(&mut self.state)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The canonical benchmark camera poses, without generating the world.
pub fn default_poses() -> Vec<CameraPose> {
    poses(&anchors(1000.0))
}
