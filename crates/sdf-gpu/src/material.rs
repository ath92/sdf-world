use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use sdf_core::material::MaterialShape;
use sdf_core::{MAX_MATERIALS, Material, MaterialRegion};

const BINDING: u32 = 15;
const MAX_REGIONS: usize = 200;
/// Uniform binding for the per-edit material palette in the bake shaders.
pub(crate) const PALETTE_BINDING: u32 = 19;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuRegion {
    centre: [f32; 4],
    half_size: [f32; 4],
    shape: [f32; 4],
    colours: [u32; 8],
}

// Keep the palette inside WebGPU's minimum uniform binding limit.
const _: () = assert!(16 + MAX_REGIONS * size_of::<GpuRegion>() <= 16 * 1024);

/// Read only by the shading pass. Existing renderers begin with zero regions.
pub(crate) struct MaterialBuffer(wgpu::Buffer);

impl MaterialBuffer {
    pub fn new(device: &wgpu::Device) -> Self {
        Self(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-material-regions"),
            size: (16 + MAX_REGIONS * size_of::<GpuRegion>()) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    pub fn layout_entry() -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding: BINDING,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    pub fn entry(&self) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding: BINDING,
            resource: self.0.as_entire_binding(),
        }
    }

    pub fn write(&self, queue: &wgpu::Queue, regions: &[MaterialRegion]) -> Result<(), String> {
        if regions.len() > MAX_REGIONS {
            return Err(format!(
                "GPU supports up to {MAX_REGIONS} material regions, got {}",
                regions.len()
            ));
        }
        let packed: Vec<_> = regions
            .iter()
            .map(|region| {
                let (sin, cos) = region.yaw.sin_cos();
                let p = region.center.as_vec3();
                let h = region.half_extents.as_vec3();
                let (kind, rounding, position, dimensions) = match region.shape {
                    MaterialShape::Solid { bounds } => {
                        (4.0, 0.0, bounds.min.as_vec3(), bounds.max.as_vec3())
                    }
                    MaterialShape::Box { rounding } => (0.0, rounding, p, h),
                    MaterialShape::Drum { rounding } => (1.0, rounding, p, h),
                    MaterialShape::Sphere => (2.0, 0.0, p, h),
                    MaterialShape::Gable => (3.0, 0.0, p, h),
                };
                GpuRegion {
                    centre: [position.x, position.y, position.z, cos as f32],
                    half_size: [dimensions.x, dimensions.y, dimensions.z, sin as f32],
                    shape: [
                        kind,
                        rounding as f32,
                        region.min_y as f32,
                        region.depth as f32,
                    ],
                    colours: region.colours,
                }
            })
            .collect();
        let header = [packed.len() as u32, 0, 0, 0];
        let mut bytes = bytemuck::bytes_of(&header).to_vec();
        bytes.extend_from_slice(bytemuck::cast_slice(&packed));
        queue.write_buffer(&self.0, 0, &bytes);
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuMaterial {
    /// Linear RGB and opacity.
    albedo: [f32; 4],
    /// Metalness, roughness, then two reserved values.
    surface: [f32; 4],
}

impl From<&Material> for GpuMaterial {
    fn from(material: &Material) -> Self {
        let albedo = material.albedo_linear().as_vec3();
        Self {
            albedo: [albedo.x, albedo.y, albedo.z, material.opacity],
            surface: [material.metalness, material.roughness, 0.0, 0.0],
        }
    }
}

/// The immutable per-revision material palette read by the bake shaders.
///
/// The trace-side material atlas already holds final per-corner values, so
/// this buffer is only needed while baking. It is a uniform rather than a
/// storage buffer because the bake pipeline already uses the WebGPU baseline
/// eight storage buffers.
pub(crate) struct MaterialPaletteBuffer(wgpu::Buffer);

impl MaterialPaletteBuffer {
    pub fn new(device: &wgpu::Device) -> Self {
        Self(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf-material-palette"),
            size: (MAX_MATERIALS * size_of::<GpuMaterial>()) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    pub fn layout_entry() -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding: PALETTE_BINDING,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    pub fn entry(&self) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding: PALETTE_BINDING,
            resource: self.0.as_entire_binding(),
        }
    }

    pub fn write(&self, queue: &wgpu::Queue, materials: &[Material]) -> Result<(), String> {
        if materials.len() > MAX_MATERIALS {
            return Err(format!(
                "GPU supports at most {MAX_MATERIALS} materials, got {}",
                materials.len()
            ));
        }
        let mut packed = vec![GpuMaterial::zeroed(); MAX_MATERIALS];
        for (slot, material) in packed.iter_mut().zip(materials) {
            *slot = material.into();
        }
        queue.write_buffer(&self.0, 0, bytemuck::cast_slice(&packed));
        Ok(())
    }
}
