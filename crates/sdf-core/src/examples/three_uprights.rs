//! An atrium with three walkable orientations and one shared flight.

use std::f64::consts::FRAC_1_SQRT_2;

use crate::player::PlayerPhysics;
use crate::{Aabb, MaterialRegion, Node, Quat, Vec3};

pub const NAME: &str = "three_uprights";

const STONE: u32 = 0xc3aa89;
const LIGHT_STONE: u32 = 0xe7d2ab;
const ARCH_STONE: u32 = 0xb99c77;
const BRONZE: u32 = 0x594638;
const TERRACOTTA: u32 = 0x9b543a;
const PATINA: u32 = 0x476965;
const WALL_FRAME: Quat = Quat::from_xyzw(0.0, 0.0, -FRAC_1_SQRT_2, FRAC_1_SQRT_2);
const GALLERY_FRAME: Quat = Quat::from_xyzw(FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2);

pub struct Landing {
    pub name: &'static str,
    pub label: &'static str,
    pub feet: Vec3,
    pub target: Vec3,
    pub orientation: Quat,
}

impl Landing {
    pub fn eye(&self) -> Vec3 {
        self.feet + self.orientation * Vec3::Y * (PlayerPhysics::EYE_HEIGHT + 0.001)
    }
}

pub const LANDINGS: [Landing; 3] = [
    Landing {
        name: "courtyard",
        label: "Courtyard",
        feet: Vec3::new(5.30, 0.66, 5.5),
        target: Vec3::new(-1.3, 3.9, -1.8),
        orientation: Quat::IDENTITY,
    },
    Landing {
        name: "wall",
        label: "Wall landing",
        feet: Vec3::new(-3.74, 6.85, -0.4),
        target: Vec3::new(-0.15, 2.4, -0.6),
        orientation: WALL_FRAME,
    },
    Landing {
        name: "gallery",
        label: "Upper gallery",
        feet: Vec3::new(-4.68, 7.7, -5.3),
        target: Vec3::new(0.0, 6.9, -2.4),
        orientation: GALLERY_FRAME,
    },
];

#[derive(Default)]
struct Atrium {
    solids: Vec<Node>,
    materials: Vec<MaterialRegion>,
}

impl Atrium {
    fn add(&mut self, node: Node, colour: u32) {
        self.materials
            .push(MaterialRegion::from_rgb(node.aabb().expand(0.015), colour));
        self.solids.push(node);
    }

    fn block(&mut self, min: Vec3, max: Vec3, colour: u32) {
        self.add(block(min, max), colour);
    }
}

fn block(min: Vec3, max: Vec3) -> Node {
    Node::translate((max + min) * 0.5, Node::cuboid((max - min) * 0.5))
}

fn beam(start: Vec3, end: Vec3, half_width: f64) -> Node {
    let span = end - start;
    Node::translate(
        (start + end) * 0.5,
        Node::rotate(
            Quat::from_rotation_arc(Vec3::Y, span.normalize()),
            Node::cuboid(Vec3::new(half_width, span.length() * 0.5, half_width)),
        ),
    )
}

// Cut along Z. The rectangular jambs meet the round head at spring_y.
fn opening(x: f64, bottom: f64, spring_y: f64, z: f64, radius: f64, depth: f64) -> Node {
    let jambs = block(
        Vec3::new(x - radius, bottom, z - depth),
        Vec3::new(x + radius, spring_y + 0.06, z + depth),
    );
    let head = Node::translate(
        Vec3::new(x, spring_y, z),
        Node::rotate_x(std::f64::consts::FRAC_PI_2, Node::cylinder(radius, depth)),
    );
    Node::union([jambs, head])
}

fn figure(atrium: &mut Atrium, feet: Vec3, facing: Quat, colour: u32) {
    let limb = |a, b| beam(a, b, 0.09);
    let coat = Node::translate(
        Vec3::new(0.0, 0.87, 0.0),
        Node::rounded_box(Vec3::new(0.23, 0.35, 0.16), 0.075),
    );
    let head = Node::translate(Vec3::new(0.0, 1.43, -0.04), Node::sphere(0.19));
    let body = Node::union([
        coat,
        head,
        limb(Vec3::new(0.0, 1.15, 0.0), Vec3::new(0.0, 1.34, -0.03)),
        limb(Vec3::new(-0.13, 0.07, -0.12), Vec3::new(-0.11, 0.63, 0.02)),
        limb(Vec3::new(0.14, 0.07, 0.08), Vec3::new(0.11, 0.63, 0.02)),
        limb(Vec3::new(-0.24, 0.62, -0.10), Vec3::new(-0.22, 1.11, 0.01)),
        limb(Vec3::new(0.27, 0.75, -0.24), Vec3::new(0.22, 1.11, 0.01)),
    ]);
    atrium.add(Node::translate(feet, Node::rotate(facing, body)), colour);
}

fn shared_stair(atrium: &mut Atrium) {
    // Each block exposes both a +Y tread and a +X tread. A 22 cm rise is
    // below the player's step height in either orientation.
    for index in 0..18 {
        let x = -3.74 + f64::from(index) * 0.22;
        let y = 4.62 - f64::from(index) * 0.22;
        atrium.block(
            Vec3::new(x - 0.43, y - 0.81, -1.8),
            Vec3::new(x, y, 1.0),
            STONE,
        );
    }

    // High courtyard landing branches sideways before the perpendicular
    // approach meets the end of the common flight.
    atrium.block(
        Vec3::new(-5.95, 3.94, 0.88),
        Vec3::new(-3.17, 4.40, 4.55),
        LIGHT_STONE,
    );
    // There is a second branch at the far end of the wall route.
    atrium.block(
        Vec3::new(-0.48, 0.58, -4.95),
        Vec3::new(0.0, 1.12, -1.69),
        LIGHT_STONE,
    );
    atrium.block(
        Vec3::new(-4.35, 4.49, -1.8),
        Vec3::new(-3.74, 8.04, 1.0),
        LIGHT_STONE,
    );

    for (z, start) in [(-1.68, -3.54), (0.88, -3.10)] {
        let rail = [Vec3::new(start, 1.26 - start, z), Vec3::new(-0.30, 1.56, z)];
        atrium.add(beam(rail[0], rail[1], 0.085), BRONZE);
        for index in [0, 3, 6, 9, 12, 15] {
            let at = rail[0].lerp(rail[1], f64::from(index) / 15.0);
            atrium.add(beam(at - Vec3::new(0.15, 0.80, 0.0), at, 0.066), BRONZE);
        }
    }

    let base = Quat::from_rotation_y(std::f64::consts::FRAC_PI_2);
    figure(atrium, Vec3::new(-2.75, 3.52, 0.44), base, TERRACOTTA);
    figure(
        atrium,
        Vec3::new(-1.10, 1.88, -1.19),
        WALL_FRAME * base,
        PATINA,
    );
}

fn courtyard(atrium: &mut Atrium) {
    atrium.block(
        Vec3::new(-6.42, -0.12, -6.31),
        Vec3::new(6.60, 0.66, 6.50),
        LIGHT_STONE,
    );
    for x in [-5.7, 5.8] {
        atrium.block(
            Vec3::new(x - 0.3, 0.58, -3.0),
            Vec3::new(x + 0.30, 0.94, 5.5),
            STONE,
        );
    }

    // The courtyard floor becomes a wall from the shared flight's other side.
    for x in [-4.7, 4.7] {
        let bounds = Aabb::new(
            Vec3::new(x - 0.085, 0.63, -5.38),
            Vec3::new(x + 0.085, 0.69, 5.72),
        );
        atrium
            .materials
            .push(MaterialRegion::from_rgb(bounds, STONE));
    }
    for z in [-5.30, 5.64] {
        let bounds = Aabb::new(
            Vec3::new(-4.78, 0.63, z - 0.085),
            Vec3::new(4.78, 0.69, z + 0.085),
        );
        atrium
            .materials
            .push(MaterialRegion::from_rgb(bounds, STONE));
    }
}

fn arcade(atrium: &mut Atrium) {
    let wall = block(Vec3::new(-6.40, 0.32, -6.94), Vec3::new(6.54, 9.28, -6.25));
    let openings = Node::union([
        opening(-4.05, 0.28, 2.50, -6.58, 1.34, 0.85),
        opening(0.0, 0.28, 4.35, -6.58, 1.80, 0.85),
        opening(4.05, 0.28, 2.50, -6.58, 1.34, 0.85),
        opening(-4.05, 5.65, 7.35, -6.58, 1.05, 0.85),
        opening(4.05, 5.65, 7.35, -6.58, 1.05, 0.85),
    ]);
    atrium.add(Node::difference(wall, openings), ARCH_STONE);

    for (x, spring, radius) in [(-4.05, 2.50, 1.34), (0.0, 4.35, 1.80), (4.05, 2.50, 1.34)] {
        let ring = Node::difference(
            opening(x, 0.4, spring, -6.19, radius + 0.23, 0.18),
            opening(x, 0.27, spring, -6.19, radius, 0.28),
        );
        atrium.add(ring, LIGHT_STONE);
    }

    // A perpendicular return with a large opening under the high landing.
    let return_wall = block(Vec3::new(-6.45, 0.2, -6.32), Vec3::new(-5.82, 8.15, 3.75));
    let return_arch = Node::rotate_y(
        std::f64::consts::FRAC_PI_2,
        opening(-0.4, 0.11, 2.96, -6.13, 1.63, 0.55),
    );
    atrium.add(Node::difference(return_wall, return_arch), STONE);
    // The arcade pier positions are laid out in centimeters.
    let pier_back_z = -628.0 / 100.0;
    for x_cm in [-619, -228, 226, 628] {
        let x = f64::from(x_cm) / 100.0;
        atrium.block(
            Vec3::new(x - 0.16, 0.65, pier_back_z),
            Vec3::new(x + 0.16, 5.82, -5.99),
            STONE,
        );
        for y in [0.83, 2.50, 5.65] {
            atrium.block(
                Vec3::new(x - 0.23, y - 0.09, pier_back_z),
                Vec3::new(x + 0.23, y + 0.09, -5.90),
                LIGHT_STONE,
            );
        }
    }
    atrium.block(
        Vec3::new(-6.38, 5.53, -6.24),
        Vec3::new(6.52, 5.67, -5.99),
        LIGHT_STONE,
    );
    atrium.block(
        Vec3::new(-6.55, 9.22, -7.04),
        Vec3::new(6.69, 9.46, -6.05),
        LIGHT_STONE,
    );
}

fn upper_gallery(atrium: &mut Atrium) {
    atrium.block(
        Vec3::new(-5.64, 6.22, -6.35),
        Vec3::new(-2.77, 9.15, -5.30),
        LIGHT_STONE,
    );
    for index in 0..14 {
        let x = -2.80 + f64::from(index) * 0.28;
        let z = -5.08 + f64::from(index) * 0.22;
        atrium.block(
            Vec3::new(x - 0.06, 6.22, z - 0.65),
            Vec3::new(x + 0.30, 9.15, z),
            STONE,
        );
    }
    atrium.block(
        Vec3::new(1.08, 6.22, -2.86),
        Vec3::new(5.2, 9.15, -2.22),
        LIGHT_STONE,
    );
    for (x, z) in [(-2.4, -5.20), (0.3, -3.28), (3.4, -2.55)] {
        atrium.add(
            beam(Vec3::new(x, 5.28, -6.31), Vec3::new(x, 6.45, z), 0.16),
            STONE,
        );
    }

    let low = Vec3::new(-2.79, 6.29, -4.18);
    let high = Vec3::new(1.16, 6.29, -1.09);
    atrium.add(beam(low, high, 0.08), BRONZE);
    for index in 0..8 {
        let top = low.lerp(high, f64::from(index) / 7.0);
        atrium.add(beam(top - Vec3::Z * 1.2, top, 0.067), BRONZE);
    }
    figure(atrium, Vec3::new(-0.42, 7.02, -3.32), GALLERY_FRAME, PATINA);
}

pub fn build() -> (Node, Vec<MaterialRegion>) {
    let mut atrium = Atrium::default();
    courtyard(&mut atrium);
    arcade(&mut atrium);
    shared_stair(&mut atrium);
    upper_gallery(&mut atrium);
    (Node::union(atrium.solids), atrium.materials)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn landings_support_the_player_and_shared_stairs_climb_in_both_frames() {
        let (scene, _) = build();
        let walk = |mut eye: Vec3, orientation: Quat, yaw, frames| {
            let mut player = PlayerPhysics::with_orientation(orientation);
            for _ in 0..frames {
                eye += player.advance(eye, yaw, [1.0, 0.0], false, 1.0 / 60.0, &scene);
            }
            eye
        };
        for landing in &LANDINGS {
            let up = landing.orientation * Vec3::Y;
            assert!(
                scene.eval(landing.feet + up * 0.01) > 0.0,
                "{}",
                landing.name
            );
            assert!(
                scene.eval(landing.feet - up * 0.01) < 0.0,
                "{}",
                landing.name
            );
            assert!(scene.eval(landing.eye()) > 0.0, "{}", landing.name);
        }

        let courtyard_start = Vec3::new(0.35, LANDINGS[0].eye().y, -0.4);
        let courtyard_end = walk(courtyard_start, Quat::IDENTITY, FRAC_PI_2, 70);
        assert!(courtyard_end.y > courtyard_start.y + 3.0, "{courtyard_end}");

        let wall_start = LANDINGS[1].eye();
        let wall_end = walk(wall_start, WALL_FRAME, -FRAC_PI_2, 97);
        assert!(wall_end.x > wall_start.x + 3.0, "{wall_end}");

        let gallery_start = LANDINGS[2].eye();
        let gallery_end = walk(gallery_start, GALLERY_FRAME, -FRAC_PI_2, 92);
        assert!(gallery_end.z > gallery_start.z + 2.0, "{gallery_end}");
    }
}
