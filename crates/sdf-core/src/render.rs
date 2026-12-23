//! CPU reference renderer.
//!
//! This is deliberately simple: sphere tracing against the compiled tape with no
//! spatial acceleration. It exists so the fast renderer has a trustworthy image
//! and depth reference.

use crate::edit::EditList;
use crate::error::CompileError;
use crate::gbuffer::GBuffer;
use crate::material::{MaterialRegion, MaterialSurface, material_at};
use crate::math::{Ray, Vec3};
use crate::scene::Node;
use crate::tape::{Tape, compile};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    /// Vertical field of view in radians.
    pub fov_y: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(3.0, 2.2, 4.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 45.0_f64.to_radians(),
        }
    }
}

impl Camera {
    pub fn new(eye: Vec3, target: Vec3, up: Vec3, fov_y: f64) -> Self {
        Self {
            eye,
            target,
            up,
            fov_y,
        }
    }

    pub fn ray(&self, u: f64, v: f64, aspect: f64) -> Ray {
        let forward = (self.target - self.eye).normalize();
        let right = forward.cross(self.up).normalize();
        let up = right.cross(forward);
        let tan_half = (self.fov_y * 0.5).tan();
        let x = (u * 2.0 - 1.0) * tan_half * aspect;
        let y = (1.0 - v * 2.0) * tan_half;
        Ray::new(self.eye, (forward + right * x + up * y).normalize())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RenderSettings {
    pub width: usize,
    pub height: usize,
    pub max_steps: u32,
    pub epsilon: f64,
    pub max_distance: f64,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            max_steps: 256,
            epsilon: 1e-4,
            max_distance: 100.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub rays: u64,
    pub hits: u64,
    pub steps: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f64,
    pub point: Vec3,
    pub normal: Vec3,
}

#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    /// RGB8, row-major, top row first.
    pub pixels: Vec<u8>,
}

impl Image {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![0; width * height * 3],
        }
    }

    pub fn set(&mut self, x: usize, y: usize, color: [u8; 3]) {
        let idx = (y * self.width + x) * 3;
        self.pixels[idx..idx + 3].copy_from_slice(&color);
    }

    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let idx = (y * self.width + x) * 3;
        [self.pixels[idx], self.pixels[idx + 1], self.pixels[idx + 2]]
    }

    pub fn to_ppm(&self) -> Vec<u8> {
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        let mut out = Vec::with_capacity(header.len() + self.pixels.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.pixels);
        out
    }
}

#[derive(Clone, Debug)]
pub struct RenderResult {
    pub image: Image,
    pub stats: RenderStats,
}

/// A CPU reference frame with its G-buffer.
#[derive(Clone, Debug)]
pub struct RenderFrame {
    pub image: Image,
    pub gbuffer: GBuffer,
    pub stats: RenderStats,
}

/// Render a scene with the CPU reference path.
pub fn render(
    scene: &Node,
    camera: &Camera,
    settings: &RenderSettings,
) -> Result<RenderResult, CompileError> {
    let frame = render_frame(scene, camera, settings)?;
    Ok(RenderResult {
        image: frame.image,
        stats: frame.stats,
    })
}

/// Render a scene and capture the hit/depth/normal G-buffer as well.
pub fn render_frame(
    scene: &Node,
    camera: &Camera,
    settings: &RenderSettings,
) -> Result<RenderFrame, CompileError> {
    render_frame_with_materials(scene, &[], camera, settings)
}

/// Render a reference frame with world-space albedo regions.
pub fn render_frame_with_materials(
    scene: &Node,
    materials: &[MaterialRegion],
    camera: &Camera,
    settings: &RenderSettings,
) -> Result<RenderFrame, CompileError> {
    render_frame_internal(scene, materials, None, camera, settings)
}

/// Render a reference frame from an ordered edit list, including per-edit
/// materials. The geometry is the list's field; the material at each hit comes
/// from the same fold the GPU bake mirrors.
pub fn render_frame_with_edit_list(
    list: &EditList,
    materials: &[MaterialRegion],
    camera: &Camera,
    settings: &RenderSettings,
) -> Result<RenderFrame, CompileError> {
    let scene = list.to_node();
    render_frame_internal(&scene, materials, Some(list), camera, settings)
}

fn render_frame_internal(
    scene: &Node,
    materials: &[MaterialRegion],
    list: Option<&EditList>,
    camera: &Camera,
    settings: &RenderSettings,
) -> Result<RenderFrame, CompileError> {
    let tape = compile(scene)?;
    let step_scale = 1.0 / scene.lipschitz().max(1.0);
    let mut image = Image::new(settings.width, settings.height);
    let mut gbuffer = GBuffer::new(settings.width, settings.height);
    let mut stats = RenderStats::default();
    let mut regs = vec![0.0; tape.register_count() as usize];
    let aspect = settings.width as f64 / settings.height as f64;

    for y in 0..settings.height {
        for x in 0..settings.width {
            let u = (x as f64 + 0.5) / settings.width as f64;
            let v = (y as f64 + 0.5) / settings.height as f64;
            let ray = camera.ray(u, v, aspect);
            stats.rays += 1;

            let (hit, steps) = trace_ray_into(&tape, ray, settings, step_scale, &mut regs);
            stats.steps += steps;
            let index = gbuffer.index(x, y);
            gbuffer.steps[index] = steps as u32;

            let color = match hit {
                Some(hit) => {
                    stats.hits += 1;
                    gbuffer.depth[index] = hit.t as f32;
                    gbuffer.hit[index] = 1;
                    gbuffer.normal[index] = [
                        hit.normal.x as f32,
                        hit.normal.y as f32,
                        hit.normal.z as f32,
                    ];
                    let painted = material_at(materials, hit.point);
                    match list {
                        Some(list) if list.has_explicit_materials() => {
                            let base = painted.unwrap_or(Vec3::new(0.78, 0.73, 0.64));
                            let surface = list.eval_material(hit.point).surface(base);
                            shade_pbr(hit.normal, camera.eye, hit.point, surface)
                        }
                        _ => shade(hit.normal, painted),
                    }
                }
                None => background(ray),
            };
            image.set(x, y, to_rgb8(color));
        }
    }

    Ok(RenderFrame {
        image,
        gbuffer,
        stats,
    })
}

/// Trace a single primary ray against the tape.
pub fn trace_ray(tape: &Tape, ray: Ray, settings: &RenderSettings, step_scale: f64) -> Option<Hit> {
    let mut regs = vec![0.0; tape.register_count() as usize];
    trace_ray_into(tape, ray, settings, step_scale, &mut regs).0
}

fn trace_ray_into(
    tape: &Tape,
    ray: Ray,
    settings: &RenderSettings,
    step_scale: f64,
    regs: &mut [f64],
) -> (Option<Hit>, u64) {
    let mut t = 0.0;
    let mut steps = 0u64;

    for _ in 0..settings.max_steps {
        steps += 1;
        let p = ray.at(t);
        let d = tape.eval_into(p, regs);
        if !d.is_finite() {
            break;
        }
        if d < settings.epsilon {
            let normal = estimate_normal(tape, p, settings.epsilon, regs);
            return (
                Some(Hit {
                    t,
                    point: p,
                    normal,
                }),
                steps,
            );
        }

        let step = (d * step_scale).max(settings.epsilon * 0.25);
        t += step;
        if t > settings.max_distance {
            break;
        }
    }

    (None, steps)
}

fn estimate_normal(tape: &Tape, p: Vec3, epsilon: f64, regs: &mut [f64]) -> Vec3 {
    let h = (epsilon * 2.0).max(1e-6);
    const K: [Vec3; 4] = [
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(-1.0, -1.0, 1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(1.0, 1.0, 1.0),
    ];
    let mut n = Vec3::ZERO;
    for k in K {
        n += k * tape.eval_into(p + k * h, regs);
    }
    n.try_normalize().unwrap_or(Vec3::Y)
}

fn background(ray: Ray) -> Vec3 {
    let t = (0.5 * (ray.dir.y + 1.0)).clamp(0.0, 1.0);
    let sky = Vec3::new(0.03, 0.04, 0.07).lerp(Vec3::new(0.30, 0.40, 0.55), t);
    gamma(sky)
}

fn shade(normal: Vec3, albedo: Option<Vec3>) -> Vec3 {
    let light = Vec3::new(-0.35, 0.8, 0.45).normalize();
    let ndl = normal.dot(light).max(0.0);
    if let Some(albedo) = albedo {
        return gamma(albedo * (0.42 + 0.58 * ndl));
    }
    let base = Vec3::new(0.78, 0.73, 0.64);
    let ambient = Vec3::new(0.10, 0.12, 0.16);
    let sky = Vec3::new(0.16, 0.20, 0.28) * (0.5 + 0.5 * normal.y);
    let color = base * (0.18 + 0.82 * ndl) + ambient + sky * 0.35;
    gamma(color)
}

fn sky_linear(dir: Vec3) -> Vec3 {
    let t = (0.5 * (dir.y + 1.0)).clamp(0.0, 1.0);
    Vec3::new(0.03, 0.04, 0.07).lerp(Vec3::new(0.30, 0.40, 0.55), t)
}

/// The CPU reference's approximate metallic-roughness shading. It mirrors the
/// clipmap's direct-sun GGX term and procedural sky reflection closely enough
/// to exercise the material fold; it is not a pixel oracle for the GPU path.
fn shade_pbr(normal: Vec3, eye: Vec3, point: Vec3, surface: MaterialSurface) -> Vec3 {
    let light = Vec3::new(-0.35, 0.8, 0.45).normalize();
    let ndl = normal.dot(light).max(0.0);
    let albedo = surface.albedo;
    let metalness = surface.metalness;
    let roughness = surface.roughness;
    let diffuse = albedo * (1.0 - metalness) * (0.42 + 0.58 * ndl);
    let to_eye = (eye - point).try_normalize().unwrap_or(Vec3::Y);
    let ndv = normal.dot(to_eye).max(1e-4);
    let f0 = Vec3::splat(0.04).lerp(albedo, metalness);

    let mut direct_specular = Vec3::ZERO;
    if ndl > 0.0 {
        let halfway = (light + to_eye).try_normalize().unwrap_or(normal);
        let ndh = normal.dot(halfway).max(0.0);
        let vdh = to_eye.dot(halfway).max(0.0);
        let a = (roughness * roughness).max(0.002);
        let a2 = a * a;
        let denom = ndh * ndh * (a2 - 1.0) + 1.0;
        let distribution = a2 / (std::f64::consts::PI * denom * denom);
        let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
        let geometry = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
        let fresnel = f0 + (Vec3::ONE - f0) * (1.0 - vdh).powf(5.0);
        direct_specular = fresnel * distribution * geometry / (4.0 * ndv * ndl)
            * ndl
            * 0.58
            * std::f64::consts::PI;
    }

    let reflected = (-to_eye).reflect(normal);
    let env = sky_linear(reflected).lerp(sky_linear(Vec3::Y), roughness);
    let env_fresnel = f0 + (Vec3::ONE - f0) * (1.0 - ndv).powf(5.0) * (1.0 - roughness);
    let env_specular = env * env_fresnel * (1.0 - 0.6 * roughness);
    gamma(diffuse + direct_specular + env_specular)
}

fn gamma(c: Vec3) -> Vec3 {
    Vec3::new(
        c.x.max(0.0).powf(1.0 / 2.2),
        c.y.max(0.0).powf(1.0 / 2.2),
        c.z.max(0.0).powf(1.0 / 2.2),
    )
    .min(Vec3::ONE)
}

fn to_rgb8(c: Vec3) -> [u8; 3] {
    [
        (c.x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c.y.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c.z.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}
