//! Error types shared by the scene graph, compiler, and tape validator.

use std::fmt;

use crate::math::Vec3;

/// A structural or numeric problem with a scene.
#[derive(Clone, Debug, PartialEq)]
pub enum SceneError {
    NonFinite(&'static str),
    SphereRadius(f64),
    CapsuleRadius(f64),
    BoxExtents(Vec3),
    BoxRounding(f64),
    Cylinder(f64, f64),
    Torus(f64, f64),
    PlaneNormal(Vec3),
    SlabAxis(u8),
    SlabWidth(f64),
    ScaleExact(f64),
    TransformScale(Vec3),
    TransformRotation,
    BlendRadius(f64),
    Offset(f64),
    ShellThickness(f64),
    RepeatCell(Vec3),
    RepeatCount([u32; 3]),
    RepeatBounds(Vec3),
    FbmTerrain(&'static str),
    SampledField(&'static str),
    EmptyCsg(&'static str),
    TooDeep(usize),
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(what) => write!(f, "{what} is not finite"),
            Self::SphereRadius(r) => write!(f, "sphere radius must be finite and > 0, got {r}"),
            Self::CapsuleRadius(r) => write!(f, "capsule radius must be finite and > 0, got {r}"),
            Self::BoxExtents(e) => write!(f, "box half-extents must be finite and > 0, got {e:?}"),
            Self::BoxRounding(r) => write!(f, "box rounding must be finite and >= 0, got {r}"),
            Self::Cylinder(r, h) => {
                write!(
                    f,
                    "cylinder radius and half-height must be finite and > 0, got {r}, {h}"
                )
            }
            Self::Torus(r, s) => {
                write!(
                    f,
                    "torus major/minor radii must be finite and > 0, got {r}, {s}"
                )
            }
            Self::PlaneNormal(n) => {
                write!(f, "plane normal must be finite and non-zero, got {n:?}")
            }
            Self::SlabAxis(axis) => write!(f, "slab axis must be 0, 1, or 2, got {axis}"),
            Self::SlabWidth(w) => write!(f, "slab half-width must be finite and > 0, got {w}"),
            Self::ScaleExact(s) => write!(f, "uniform scale must be finite and > 0, got {s}"),
            Self::TransformScale(s) => {
                write!(f, "transform scale must be finite and non-zero, got {s:?}")
            }
            Self::TransformRotation => {
                write!(f, "transform rotation must be finite and normalized")
            }
            Self::BlendRadius(k) => {
                write!(f, "smooth blend radius must be finite and > 0, got {k}")
            }
            Self::Offset(d) => write!(f, "offset distance must be finite, got {d}"),
            Self::ShellThickness(t) => write!(f, "shell thickness must be finite and > 0, got {t}"),
            Self::RepeatCell(cell) => {
                write!(
                    f,
                    "repeat cell must be finite and > 0 on every axis, got {cell:?}"
                )
            }
            Self::RepeatCount(count) => {
                write!(
                    f,
                    "repeat count must be non-zero on every axis, got {count:?}"
                )
            }
            Self::RepeatBounds(cell) => {
                write!(
                    f,
                    "repeat child must fit inside ±cell/2 when repeating; cell is {cell:?}"
                )
            }
            Self::FbmTerrain(reason) => write!(f, "invalid fBM terrain: {reason}"),
            Self::SampledField(reason) => write!(f, "invalid sampled field: {reason}"),
            Self::EmptyCsg(op) => write!(f, "{op} needs at least one child"),
            Self::TooDeep(depth) => write!(f, "scene nesting exceeds the {depth}-level limit"),
        }
    }
}

impl std::error::Error for SceneError {}

/// A problem while lowering a scene graph to a tape.
#[derive(Clone, Debug, PartialEq)]
pub enum CompileError {
    Scene(SceneError),
    TooManyRegisters,
    TooManyConstants,
    SingularTransform,
    InvalidTape(String),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scene(e) => write!(f, "scene validation failed: {e}"),
            Self::TooManyRegisters => write!(f, "tape needs more than u16::MAX registers"),
            Self::TooManyConstants => {
                write!(f, "tape needs more than 65535 constants")
            }
            Self::SingularTransform => write!(f, "transform matrix is singular"),
            Self::InvalidTape(e) => write!(f, "tape validation failed: {e}"),
        }
    }
}

impl std::error::Error for CompileError {}

impl From<SceneError> for CompileError {
    fn from(value: SceneError) -> Self {
        Self::Scene(value)
    }
}

/// A problem in a compiled tape (a compiler bug or a corrupted tape).
#[derive(Clone, Debug, PartialEq)]
pub enum TapeError {
    RegisterOutOfRange {
        pc: usize,
        reg: u16,
        registers: u16,
    },
    ConstantOutOfRange {
        pc: usize,
        index: u32,
        constants: usize,
    },
    ReadBeforeWrite {
        pc: usize,
        reg: u16,
    },
    OutputUndefined {
        output: u16,
    },
}

impl fmt::Display for TapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RegisterOutOfRange { pc, reg, registers } => {
                write!(
                    f,
                    "instruction {pc}: register {reg} out of range (registers = {registers})"
                )
            }
            Self::ConstantOutOfRange {
                pc,
                index,
                constants,
            } => {
                write!(
                    f,
                    "instruction {pc}: constant {index} out of range (constants = {constants})"
                )
            }
            Self::ReadBeforeWrite { pc, reg } => {
                write!(f, "instruction {pc}: register {reg} read before write")
            }
            Self::OutputUndefined { output } => {
                write!(f, "output register {output} is never written")
            }
        }
    }
}

impl std::error::Error for TapeError {}
