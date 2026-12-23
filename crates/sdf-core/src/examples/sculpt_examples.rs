//! Editable studio pieces for the sculpt shelf. Each solid part is a
//! material-bearing edit. Local CSG constructs a single shaped part, such as
//! a hollow ear or polygonal frustum, with one material throughout.

use std::f64::consts::TAU;

use crate::{CameraPose, EditList, EditOp, Material, MaterialId, Node, Quat, Transform, Vec3};

pub const SCULPT_EXAMPLE_SCALE: f64 = 4.0;

pub struct SculptExample {
    pub name: &'static str,
    pub label: &'static str,
    pub pose: CameraPose,
    pub build: fn() -> EditList,
}

pub const SCULPT_EXAMPLES: [SculptExample; 3] = [
    SculptExample {
        name: "sculpt_portrait",
        label: "Terracotta Portrait",
        pose: CameraPose {
            name: "sculpt_portrait",
            eye: scene_position(0.0, 0.044, 4.25826),
            target: scene_position(0.0, 0.044, 0.09),
        },
        build: portrait,
    },
    SculptExample {
        name: "sculpt_rover",
        label: "Pip the Rover",
        pose: CameraPose {
            name: "sculpt_rover",
            eye: scene_position(0.0, 0.028, 4.35237),
            target: scene_position(0.0, 0.028, 0.0),
        },
        build: rover,
    },
    SculptExample {
        name: "sculpt_snow_cone",
        label: "Snow Cone Cottage",
        pose: CameraPose {
            name: "sculpt_snow_cone",
            eye: scene_position(0.0, -0.10, 4.46428),
            target: scene_position(0.0, -0.10, 0.0),
        },
        build: snow_cone,
    },
];

const fn scene_position(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(
        x * SCULPT_EXAMPLE_SCALE,
        y * SCULPT_EXAMPLE_SCALE,
        z * SCULPT_EXAMPLE_SCALE,
    )
}

pub fn sculpt_example(name: &str) -> Option<&'static SculptExample> {
    SCULPT_EXAMPLES.iter().find(|example| example.name == name)
}

fn colour(list: &mut EditList, rgb: [u8; 3], roughness: f32) -> MaterialId {
    list.add_material(Material::new(rgb, 0.0, roughness))
        .expect("authored sculpt material")
}

fn add_part(list: &mut EditList, material: MaterialId, node: Node) {
    list.push_with_material(
        EditOp::Union,
        Node::scale_exact(SCULPT_EXAMPLE_SCALE, node),
        Some(material),
    );
}

fn add_parts(list: &mut EditList, material: MaterialId, parts: impl IntoIterator<Item = Node>) {
    for part in parts {
        add_part(list, material, part);
    }
}

fn blend_part(list: &mut EditList, material: MaterialId, node: Node, k: f64) {
    list.push_with_material(
        EditOp::SmoothUnion {
            k: k * SCULPT_EXAMPLE_SCALE,
        },
        Node::scale_exact(SCULPT_EXAMPLE_SCALE, node),
        Some(material),
    );
}

fn cut_part(list: &mut EditList, node: Node, k: f64) {
    let op = if k > 0.0 {
        EditOp::SmoothSubtract {
            k: k * SCULPT_EXAMPLE_SCALE,
        }
    } else {
        EditOp::Subtract
    };
    list.push(op, Node::scale_exact(SCULPT_EXAMPLE_SCALE, node));
}

fn ball(center: Vec3, radius: f64) -> Node {
    Node::translate(center, Node::sphere(radius))
}

fn oval(center: Vec3, radii: Vec3) -> Node {
    rotated_oval(center, radii, 0.0)
}

fn rotated_oval(center: Vec3, radii: Vec3, roll: f64) -> Node {
    // Stretch a sphere along its larger axes. Keeping the shortest scale
    // at one gives a conservative distance field for the sculpt picker,
    // even when a small, thin feature is part of the same scene.
    let radius = radii.min_element();
    Node::transform(
        Transform::from_trs(center, Quat::from_rotation_z(roll), radii / radius),
        Node::sphere(radius),
    )
}

fn soft_box(center: Vec3, half: Vec3, radius: f64) -> Node {
    Node::translate(center, Node::rounded_box(half, radius))
}

fn bar(from: Vec3, to: Vec3, radius: f64) -> Node {
    let axis = to - from;
    Node::transform(
        Transform::from_trs(
            (from + to) * 0.5,
            Quat::from_rotation_arc(Vec3::Y, axis.normalize()),
            Vec3::ONE,
        ),
        Node::rounded_box(
            Vec3::new(radius, axis.length() * 0.5 + radius, radius),
            radius,
        ),
    )
}

fn line(points: &[Vec3], radius: f64) -> impl Iterator<Item = Node> + '_ {
    points
        .windows(2)
        .map(move |pair| bar(pair[0], pair[1], radius))
}

fn pedestal(radius: f64, bottom: f64, top: f64) -> Node {
    let bevel = 0.035;
    Node::translate(
        Vec3::new(0.0, (bottom + top) * 0.5, 0.0),
        Node::offset(
            Node::cylinder(radius - bevel, (top - bottom) * 0.5 - bevel),
            bevel,
        ),
    )
}

fn portrait() -> EditList {
    use Vec3 as V;

    let mut scene = EditList::default();
    let clay = colour(&mut scene, [200, 125, 92], 0.86);
    let lips = colour(&mut scene, [157, 76, 61], 0.72);
    let hair = colour(&mut scene, [42, 59, 61], 0.81);
    let crest = colour(&mut scene, [57, 80, 79], 0.74);
    let gold = colour(&mut scene, [226, 160, 69], 0.42);

    // A long cranium, tapering jaw and broad cheek planes set the silhouette.
    let skull = oval(V::new(0.0, 0.54, -0.04), V::new(0.70, 0.80, 0.61));
    let jaw = oval(V::new(0.0, 0.05, 0.11), V::new(0.55, 0.57, 0.53));
    let chin = oval(V::new(0.0, -0.36, 0.31), V::new(0.31, 0.22, 0.31));
    add_part(&mut scene, clay, skull);
    blend_part(&mut scene, clay, jaw, 0.18);
    blend_part(&mut scene, clay, chin, 0.10);
    for side in [-1.0, 1.0] {
        let cheek = oval(V::new(side * 0.39, 0.22, 0.28), V::new(0.262, 0.251, 0.271));
        let socket = oval(
            V::new(side * 0.31, 0.497, 0.626),
            V::new(0.227, 0.124, 0.116),
        );
        let lid = oval(
            V::new(side * 0.296, 0.472, 0.515),
            V::new(0.194, 0.104, 0.091),
        );
        let ear = oval(V::new(side * 0.66, 0.29, -0.03), V::new(0.14, 0.235, 0.15));
        let ear_cup = oval(
            V::new(side * 0.737, 0.32, 0.105),
            V::new(0.080, 0.139, 0.090),
        );
        blend_part(&mut scene, clay, cheek, 0.115);
        cut_part(&mut scene, socket, 0.025);
        blend_part(&mut scene, clay, lid, 0.044);
        blend_part(&mut scene, clay, Node::difference(ear, ear_cup), 0.062);
    }

    let neck = oval(V::new(0.0, -0.60, -0.03), V::new(0.34, 0.46, 0.36));
    let shoulders = oval(V::new(0.0, -1.025, -0.08), V::new(0.83, 0.25, 0.48));
    blend_part(
        &mut scene,
        clay,
        Node::smooth_union(neck, shoulders, 0.17),
        0.16,
    );
    let bridge = oval(V::new(0.0, 0.348, 0.525), V::new(0.104, 0.259, 0.163));
    let tip = oval(V::new(0.0, 0.158, 0.651), V::new(0.132, 0.098, 0.142));
    let nose = Node::smooth_union(bridge, tip, 0.083);
    blend_part(&mut scene, clay, nose, 0.095);
    for x in [-0.100, 0.100] {
        blend_part(&mut scene, clay, ball(V::new(x, 0.112, 0.638), 0.078), 0.06);
        cut_part(
            &mut scene,
            oval(V::new(x, 0.061, 0.719), V::new(0.040, 0.036, 0.056)),
            0.0,
        );
    }

    add_parts(
        &mut scene,
        lips,
        [
            oval(V::new(-0.076, -0.121, 0.633), V::new(0.137, 0.038, 0.050)),
            oval(V::new(0.076, -0.121, 0.633), V::new(0.137, 0.038, 0.050)),
            oval(V::new(0.0, -0.177, 0.620), V::new(0.182, 0.042, 0.052)),
        ],
    );
    for s in [-1.0, 1.0] {
        // A soft crease over each closed lid gives the face a resting expression.
        add_parts(
            &mut scene,
            lips,
            line(
                &[
                    V::new(s * 0.137, 0.479, 0.548),
                    V::new(s * 0.213, 0.450, 0.594),
                    V::new(s * 0.311, 0.443, 0.607),
                    V::new(s * 0.404, 0.462, 0.590),
                    V::new(s * 0.476, 0.505, 0.539),
                ],
                0.021,
            ),
        );
        add_parts(
            &mut scene,
            hair,
            line(
                &[
                    V::new(s * 0.139, 0.639, 0.525),
                    V::new(s * 0.275, 0.682, 0.527),
                    V::new(s * 0.391, 0.674, 0.475),
                    V::new(s * 0.483, 0.633, 0.414),
                ],
                0.027,
            ),
        );
        add_parts(
            &mut scene,
            gold,
            [
                ball(V::new(s * 0.709, 0.101, 0.105), 0.058),
                Node::translate(
                    V::new(s * 0.721, -0.047, 0.117),
                    Node::rotate_x(1.39, Node::torus(0.108, 0.023)),
                ),
            ],
        );
    }

    // The rear cap leaves the face open. The overlapping front locks follow
    // an asymmetric part above the brows and read as carved ribbons in orbit.
    let cap = oval(V::new(0.0, 0.77, -0.235), V::new(0.755, 0.677, 0.566));
    add_parts(
        &mut scene,
        hair,
        [
            cap,
            rotated_oval(V::new(-0.27, 1.051, 0.18), V::new(0.51, 0.308, 0.413), 0.44),
            rotated_oval(
                V::new(0.37, 0.984, 0.15),
                V::new(0.355, 0.300, 0.405),
                -0.58,
            ),
            oval(V::new(0.06, 0.53, -0.68), V::new(0.39, 0.36, 0.275)),
        ],
    );
    add_parts(
        &mut scene,
        crest,
        [
            rotated_oval(V::new(-0.26, 1.157, 0.17), V::new(0.51, 0.165, 0.387), 0.48),
            rotated_oval(
                V::new(-0.30, 1.015, 0.36),
                V::new(0.405, 0.130, 0.241),
                0.40,
            ),
            rotated_oval(
                V::new(0.42, 1.027, 0.31),
                V::new(0.305, 0.128, 0.255),
                -0.68,
            ),
        ],
    );
    add_part(&mut scene, hair, pedestal(0.65, -1.36, -1.105));
    add_part(
        &mut scene,
        gold,
        Node::translate(V::new(0.0, -1.285, 0.0), Node::torus(0.647, 0.018)),
    );
    scene
}

fn rover() -> EditList {
    use Vec3 as V;

    let mut scene = EditList::default();
    let rubber = colour(&mut scene, [37, 49, 61], 0.83);
    let enamel = colour(&mut scene, [45, 154, 153], 0.42);
    let dark_teal = colour(&mut scene, [36, 106, 108], 0.56);
    let cream = colour(&mut scene, [236, 222, 181], 0.67);
    let amber = colour(&mut scene, [244, 164, 54], 0.52);
    let coral = colour(&mut scene, [222, 85, 68], 0.58);
    let screen = colour(&mut scene, [22, 37, 53], 0.33);
    let mint = colour(&mut scene, [157, 247, 215], 0.35);

    add_part(&mut scene, dark_teal, pedestal(0.80, -1.24, -1.07));
    add_part(
        &mut scene,
        cream,
        Node::translate(V::new(0.0, -1.186, 0.0), Node::torus(0.794, 0.023)),
    );
    for x in [-0.32, 0.32] {
        add_parts(
            &mut scene,
            rubber,
            [
                soft_box(V::new(x, -0.985, 0.105), V::new(0.226, 0.110, 0.321), 0.075),
                bar(V::new(x, -0.912, -0.04), V::new(x, -0.465, -0.04), 0.107),
            ],
        );
        add_part(
            &mut scene,
            enamel,
            soft_box(V::new(x, -0.909, 0.12), V::new(0.218, 0.116, 0.297), 0.095),
        );
        add_part(
            &mut scene,
            cream,
            soft_box(V::new(x, -0.919, 0.339), V::new(0.169, 0.076, 0.082), 0.055),
        );
    }

    // The raised left arm bends at a visible hinge. The other hand rests
    // low on the opposite side to keep the gesture clear in silhouette.
    let left_elbow = V::new(-0.735, 0.045, 0.03);
    let left_wrist = V::new(-0.958, 0.478, 0.115);
    let right_elbow = V::new(0.611, -0.349, 0.036);
    let right_wrist = V::new(0.723, -0.545, 0.153);
    for (shoulder, elbow, wrist) in [
        (V::new(-0.451, -0.17, 0.00), left_elbow, left_wrist),
        (V::new(0.445, -0.18, 0.02), right_elbow, right_wrist),
    ] {
        add_parts(
            &mut scene,
            rubber,
            [bar(shoulder, elbow, 0.109), ball(elbow, 0.137)],
        );
        add_part(
            &mut scene,
            cream,
            bar(elbow.lerp(wrist, 0.30), wrist, 0.116),
        );
        add_part(
            &mut scene,
            coral,
            ball(elbow + V::new(0.0, 0.0, 0.105), 0.084),
        );
    }
    add_parts(
        &mut scene,
        amber,
        [
            ball(right_wrist + V::new(0.022, -0.080, 0.016), 0.143),
            oval(
                left_wrist + V::new(-0.025, 0.084, 0.012),
                V::new(0.136, 0.147, 0.095),
            ),
            bar(
                V::new(-1.073, 0.604, 0.132),
                V::new(-1.147, 0.744, 0.132),
                0.050,
            ),
            bar(
                V::new(-1.001, 0.627, 0.132),
                V::new(-1.034, 0.794, 0.132),
                0.056,
            ),
            bar(
                V::new(-0.941, 0.603, 0.128),
                V::new(-0.920, 0.754, 0.128),
                0.049,
            ),
            bar(
                V::new(-0.933, 0.537, 0.133),
                V::new(-0.854, 0.615, 0.139),
                0.055,
            ),
        ],
    );
    add_part(
        &mut scene,
        enamel,
        soft_box(V::new(0.0, -0.303, 0.0), V::new(0.510, 0.397, 0.341), 0.214),
    );
    add_part(
        &mut scene,
        cream,
        soft_box(
            V::new(0.0, -0.304, 0.328),
            V::new(0.282, 0.190, 0.079),
            0.075,
        ),
    );
    for (x, light) in [(-0.135, coral), (0.0, amber), (0.135, enamel)] {
        add_part(&mut scene, light, ball(V::new(x, -0.268, 0.405), 0.044));
    }
    add_part(
        &mut scene,
        dark_teal,
        bar(
            V::new(-0.105, -0.368, 0.403),
            V::new(0.105, -0.368, 0.403),
            0.027,
        ),
    );

    let collar = Node::translate(V::new(0.0, 0.086, 0.0), Node::torus(0.277, 0.093));
    add_parts(
        &mut scene,
        amber,
        [
            collar,
            ball(V::new(0.277, 0.069, 0.226), 0.128),
            bar(
                V::new(0.277, 0.063, 0.256),
                V::new(0.391, -0.243, 0.280),
                0.086,
            ),
        ],
    );
    add_part(
        &mut scene,
        enamel,
        soft_box(V::new(0.0, 0.482, 0.0), V::new(0.601, 0.424, 0.398), 0.252),
    );
    add_part(
        &mut scene,
        cream,
        soft_box(
            V::new(0.0, 0.483, 0.317),
            V::new(0.504, 0.316, 0.161),
            0.147,
        ),
    );
    add_part(
        &mut scene,
        screen,
        soft_box(
            V::new(0.0, 0.490, 0.431),
            V::new(0.421, 0.237, 0.092),
            0.090,
        ),
    );
    for x in [-0.205, 0.205] {
        add_part(
            &mut scene,
            mint,
            bar(V::new(x, 0.473, 0.525), V::new(x, 0.558, 0.525), 0.045),
        );
    }
    add_parts(
        &mut scene,
        mint,
        line(
            &[
                V::new(-0.083, 0.411, 0.521),
                V::new(-0.043, 0.372, 0.525),
                V::new(0.046, 0.372, 0.525),
                V::new(0.088, 0.413, 0.521),
            ],
            0.022,
        ),
    );

    for s in [-1.0, 1.0] {
        add_part(
            &mut scene,
            dark_teal,
            Node::translate(
                V::new(s * 0.597, 0.488, 0.0),
                Node::rotate_z(TAU / 4.0, Node::cylinder(0.179, 0.085)),
            ),
        );
        add_part(
            &mut scene,
            amber,
            ball(V::new(s * 0.649, 0.489, 0.018), 0.109),
        );
    }
    add_part(
        &mut scene,
        rubber,
        bar(
            V::new(0.268, 0.840, -0.052),
            V::new(0.399, 1.179, -0.062),
            0.059,
        ),
    );
    add_part(&mut scene, coral, ball(V::new(0.410, 1.222, -0.063), 0.118));
    scene
}

/// A polygonal frustum with its base at y = 0. The bounding cylinder also
/// supplies the two caps, so the intersected planes remain spatially bounded.
fn frustum(bottom: f64, top: f64, height: f64, sides: u32) -> Node {
    let slope = (bottom - top) / height;
    let length = 1.0_f64.hypot(slope);
    let caps = Node::translate(
        Vec3::Y * (height / 2.0),
        Node::cylinder(
            bottom.max(top) / (TAU / (2.0 * f64::from(sides))).cos(),
            height / 2.0,
        ),
    );
    let planes = (0..sides).map(|i| {
        let angle = (f64::from(i) + 0.5) * TAU / f64::from(sides);
        let (sin, cos) = angle.sin_cos();
        Node::plane(Vec3::new(cos, slope, sin) / length, bottom / length)
    });
    Node::intersection(std::iter::once(caps).chain(planes))
}

fn snow_cone() -> EditList {
    use Vec3 as V;

    let mut scene = EditList::default();
    let wafer = colour(&mut scene, [170, 99, 48], 0.88);
    let waffle = colour(&mut scene, [223, 151, 68], 0.84);
    let snow = colour(&mut scene, [223, 240, 240], 0.88);
    let drift = colour(&mut scene, [178, 215, 223], 0.90);
    let pine = colour(&mut scene, [47, 119, 111], 0.76);
    let green_tip = colour(&mut scene, [69, 150, 128], 0.78);
    let jam = colour(&mut scene, [184, 71, 64], 0.75);
    let roof = colour(&mut scene, [111, 58, 64], 0.75);
    let biscuit = colour(&mut scene, [235, 184, 106], 0.71);
    let honey = colour(&mut scene, [255, 202, 105], 0.42);
    let ice = colour(&mut scene, [75, 171, 191], 0.39);

    // Blend the snow mounds together before attaching the wafer and details.
    add_part(
        &mut scene,
        snow,
        oval(V::new(0.0, -0.328, 0.0), V::new(1.040, 0.194, 1.034)),
    );
    blend_part(
        &mut scene,
        snow,
        oval(V::new(-0.30, -0.218, -0.30), V::new(0.69, 0.187, 0.64)),
        0.080,
    );

    let base_y = -1.34;
    let rim_y = -0.42;
    let base_radius = 0.30;
    let rim_radius = 1.035;
    let sides = 12;
    add_part(
        &mut scene,
        wafer,
        Node::translate(
            V::Y * base_y,
            frustum(base_radius, rim_radius, rim_y - base_y, sides),
        ),
    );
    // Raised diagonal ribs lie on each flat face of the wafer cup.
    for i in 0..sides {
        let angle = (f64::from(i) + 0.5) * TAU / f64::from(sides);
        let (sin, cos) = angle.sin_cos();
        let outward = V::new(cos, 0.0, sin);
        let tangent = V::new(-sin, 0.0, cos);
        let on_wafer = |fraction: f64, across: f64| {
            let apothem = base_radius + fraction * (rim_radius - base_radius);
            outward * apothem
                + V::Y * (base_y + fraction * (rim_y - base_y))
                + tangent * (across * apothem * (TAU / (2.0 * f64::from(sides))).tan())
        };
        add_parts(
            &mut scene,
            waffle,
            [
                bar(on_wafer(0.18, -0.90), on_wafer(0.91, 0.89), 0.026),
                bar(on_wafer(0.18, 0.90), on_wafer(0.91, -0.89), 0.026),
            ],
        );
    }
    add_parts(
        &mut scene,
        waffle,
        [
            Node::translate(V::Y * rim_y, Node::torus(1.041, 0.070)),
            Node::translate(V::Y * (base_y + 0.047), Node::torus(0.337, 0.031)),
        ],
    );
    add_part(
        &mut scene,
        drift,
        oval(V::new(0.0, -0.399, 0.0), V::new(1.046, 0.197, 1.046)),
    );

    for (x, y, z, scale) in [
        (-0.58, -0.105, -0.33, 1.0),
        (-0.86, -0.197, 0.03, 0.70),
        (0.64, -0.158, -0.43, 0.79),
    ] {
        let origin = V::new(x, y, z);
        add_part(
            &mut scene,
            wafer,
            Node::translate(origin + V::Y * 0.070, Node::cylinder(0.054 * scale, 0.133)),
        );
        for (height, radius, length, material) in [
            (0.13, 0.244, 0.320, pine),
            (0.27, 0.190, 0.290, green_tip),
            (0.43, 0.135, 0.270, snow),
        ] {
            add_part(
                &mut scene,
                material,
                Node::translate(
                    origin + V::Y * (height * scale),
                    Node::scale_exact(scale, frustum(radius, 0.021, length, 8)),
                ),
            );
        }
    }

    // Gabled cottage with inset windows, contrasting eaves and snow slabs.
    let house = V::new(0.22, 0.113, -0.225);
    let wall = soft_box(house, V::new(0.321, 0.285, 0.302), 0.037);
    let gable = Node::intersection([
        soft_box(house + V::Y * 0.319, V::new(0.317, 0.233, 0.297), 0.026),
        Node::translate(
            house + V::Y * 0.252,
            Node::rotate_z(TAU / 8.0, Node::cuboid(V::new(0.270, 0.270, 0.299))),
        ),
    ]);
    add_parts(&mut scene, jam, [wall, gable]);

    for s in [-1.0, 1.0] {
        let slope = Node::rotate_z(
            -s * TAU / 8.0,
            Node::rounded_box(V::new(0.277, 0.054, 0.365), 0.040),
        );
        let ridge = house + V::new(s * 0.183, 0.463, 0.0);
        add_part(&mut scene, roof, Node::translate(ridge, slope.clone()));
        add_part(
            &mut scene,
            snow,
            Node::translate(ridge + V::new(-s * 0.010, 0.061, -0.005), slope),
        );
    }

    let chimney = house + V::new(0.209, 0.612, -0.146);
    add_part(
        &mut scene,
        jam,
        soft_box(chimney, V::new(0.066, 0.146, 0.070), 0.025),
    );
    add_part(
        &mut scene,
        snow,
        soft_box(chimney + V::Y * 0.145, V::new(0.083, 0.034, 0.086), 0.024),
    );
    add_part(
        &mut scene,
        biscuit,
        soft_box(
            house + V::new(-0.103, -0.086, 0.310),
            V::new(0.097, 0.183, 0.052),
            0.051,
        ),
    );
    add_part(
        &mut scene,
        roof,
        soft_box(
            house + V::new(-0.103, -0.095, 0.346),
            V::new(0.069, 0.157, 0.040),
            0.037,
        ),
    );
    add_part(
        &mut scene,
        honey,
        ball(house + V::new(-0.070, -0.089, 0.383), 0.029),
    );

    let window = house + V::new(0.150, 0.085, 0.309);
    add_part(
        &mut scene,
        biscuit,
        soft_box(window, V::new(0.111, 0.109, 0.039), 0.030),
    );
    add_part(
        &mut scene,
        honey,
        soft_box(window + V::Z * 0.030, V::new(0.083, 0.080, 0.028), 0.018),
    );
    let glass = window + V::Z * 0.057;
    add_parts(
        &mut scene,
        roof,
        [
            bar(glass - V::X * 0.076, glass + V::X * 0.076, 0.012),
            bar(glass - V::Y * 0.074, glass + V::Y * 0.074, 0.012),
        ],
    );
    add_part(
        &mut scene,
        biscuit,
        oval(
            house + V::new(0.0, 0.376, 0.300),
            V::new(0.062, 0.062, 0.034),
        ),
    );

    add_part(
        &mut scene,
        ice,
        oval(V::new(-0.493, -0.167, 0.447), V::new(0.272, 0.054, 0.239)),
    );
    for (x, y, z, angle) in [
        (0.114, -0.135, 0.192, 0.10),
        (0.185, -0.140, 0.330, -0.22),
        (0.274, -0.150, 0.458, -0.50),
        (0.352, -0.167, 0.588, -0.29),
        (0.375, -0.210, 0.727, 0.17),
    ] {
        add_part(
            &mut scene,
            biscuit,
            Node::translate(
                V::new(x, y, z),
                Node::rotate_y(angle, Node::rounded_box(V::new(0.102, 0.036, 0.050), 0.024)),
            ),
        );
    }

    let snowman = V::new(0.694, -0.105, 0.278);
    add_parts(
        &mut scene,
        snow,
        [ball(snowman, 0.131), ball(snowman + V::Y * 0.166, 0.100)],
    );
    add_part(
        &mut scene,
        jam,
        Node::translate(snowman + V::Y * 0.104, Node::torus(0.083, 0.027)),
    );
    add_parts(
        &mut scene,
        roof,
        [
            ball(snowman + V::new(-0.039, 0.185, 0.093), 0.019),
            ball(snowman + V::new(0.032, 0.185, 0.097), 0.019),
        ],
    );
    add_part(
        &mut scene,
        honey,
        bar(
            snowman + V::new(0.0, 0.154, 0.087),
            snowman + V::new(0.009, 0.150, 0.147),
            0.020,
        ),
    );
    scene
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Ray;

    #[test]
    fn opening_brush_rays_can_reach_each_sculpture() {
        for example in &SCULPT_EXAMPLES {
            let list = (example.build)();
            list.validate_materials().unwrap();
            // Every solid is an explicitly material-bearing part. Cutters
            // expose the material of the solid they carve.
            for edit in list.edits() {
                assert_eq!(edit.material.is_none(), edit.op.is_subtract());
                let Node::ScaleExact { child, .. } = &edit.node else {
                    panic!("expected a scaled part");
                };
                assert!(!matches!(child.as_ref(), Node::Union(_)));
            }
            assert!(crate::examples::example_materials(example.name).is_empty());
            let node = list.to_node();
            node.validate().unwrap();

            let pose = example.pose;
            assert_eq!(pose.eye.x, 0.0);
            assert_eq!((pose.target - pose.eye).normalize(), Vec3::NEG_Z);
            let ray = Ray::new(pose.eye, (pose.target - pose.eye).normalize());
            // Use the shelf's pick tolerance and step budget. A single thin
            // feature can otherwise slow every ray enough to miss the model.
            let mut travel = 0.0;
            let lipschitz = node.lipschitz().max(1.0);
            let hit = (0..256).any(|_| {
                let distance = node.eval(ray.at(travel)).abs();
                travel += (distance / lipschitz).max(1e-4);
                distance < 1e-3
            });
            assert!(
                hit,
                "{} cannot be sculpted from its opening view",
                example.name
            );
        }
    }
}
