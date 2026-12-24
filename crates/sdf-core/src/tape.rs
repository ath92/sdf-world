//! Straight-line SSA tape and the scene-graph compiler.
//!
//! The tape is deliberately small and scalar: every instruction writes one f64
//! register. This is slow compared to a JIT, but it is the semantic reference for
//! the GPU interpreter and it is trivial to validate.

use std::collections::HashMap;

use crate::error::{CompileError, SceneError, TapeError};
use crate::interval::Interval;
use crate::math::{Aabb, Mat4, Vec3};
use crate::ops::{smooth_max, smooth_min};
use crate::primitive::Primitive;
use crate::sampled_field;
use crate::scene::Node;

pub type Reg = u16;

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    InputX,
    InputY,
    InputZ,
    Const,
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Sqrt,
    Square,
    Min,
    Max,
    SmoothMin,
    SmoothMax,
    Copy,
    Floor,
    /// Evaluate a [`crate::primitive::FbmTerrain`] at the point held by
    /// registers `a`, `b`, and the high byte of `imm`.
    ///
    /// `imm & 0xFFFF` is the first of six consecutive constants holding the
    /// primitive's parameter block; `imm >> 16` is the z register. Packing three
    /// inputs this way keeps the two-word GPU instruction format and avoids
    /// adding thousands of scalar instructions for one terrain octave stack.
    FbmTerrain,
    /// Trilinear grid with a packed sample block and the same register layout as FbmTerrain.
    SampledField,
}

/// Number of constants in an `Op::FbmTerrain` parameter block.
pub const FBM_TERRAIN_PARAM_COUNT: u32 = 6;
/// Mask that extracts the parameter-block base from an `Op::FbmTerrain` immediate.
pub const FBM_TERRAIN_BASE_MASK: u32 = 0xFFFF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instr {
    pub op: Op,
    pub dst: Reg,
    pub a: Reg,
    pub b: Reg,
    /// Opcode-specific immediate, usually a constant-pool index.
    pub imm: u32,
}

#[derive(Clone, Debug)]
pub struct Tape {
    instrs: Vec<Instr>,
    constants: Vec<f64>,
    registers: u16,
    output: Reg,
}

impl Tape {
    pub fn instrs(&self) -> &[Instr] {
        &self.instrs
    }

    pub fn constants(&self) -> &[f64] {
        &self.constants
    }

    pub fn register_count(&self) -> u16 {
        self.registers
    }

    pub fn instruction_count(&self) -> usize {
        self.instrs.len()
    }

    pub fn output(&self) -> Reg {
        self.output
    }

    pub fn eval(&self, p: Vec3) -> f64 {
        let mut regs = vec![0.0; self.registers as usize];
        self.eval_into(p, &mut regs)
    }

    /// Evaluate into a caller-provided register scratch buffer.
    ///
    /// `regs.len()` must be at least [`Tape::register_count`]. The tape validator
    /// guarantees that every register is written before it is read.
    pub fn eval_into(&self, p: Vec3, regs: &mut [f64]) -> f64 {
        debug_assert!(regs.len() >= self.registers as usize);

        for ins in &self.instrs {
            let dst = ins.dst as usize;
            match ins.op {
                Op::InputX => regs[dst] = p.x,
                Op::InputY => regs[dst] = p.y,
                Op::InputZ => regs[dst] = p.z,
                Op::Const => regs[dst] = self.constants[ins.imm as usize],
                Op::Add => regs[dst] = regs[ins.a as usize] + regs[ins.b as usize],
                Op::Sub => regs[dst] = regs[ins.a as usize] - regs[ins.b as usize],
                Op::Mul => regs[dst] = regs[ins.a as usize] * regs[ins.b as usize],
                Op::Div => regs[dst] = regs[ins.a as usize] / regs[ins.b as usize],
                Op::Neg => regs[dst] = -regs[ins.a as usize],
                Op::Abs => regs[dst] = regs[ins.a as usize].abs(),
                Op::Sqrt => regs[dst] = regs[ins.a as usize].sqrt(),
                Op::Square => {
                    let a = regs[ins.a as usize];
                    regs[dst] = a * a;
                }
                Op::Min => regs[dst] = regs[ins.a as usize].min(regs[ins.b as usize]),
                Op::Max => regs[dst] = regs[ins.a as usize].max(regs[ins.b as usize]),
                Op::SmoothMin => {
                    regs[dst] = smooth_min(
                        regs[ins.a as usize],
                        regs[ins.b as usize],
                        self.constants[ins.imm as usize],
                    )
                }
                Op::SmoothMax => {
                    regs[dst] = smooth_max(
                        regs[ins.a as usize],
                        regs[ins.b as usize],
                        self.constants[ins.imm as usize],
                    )
                }
                Op::Copy => regs[dst] = regs[ins.a as usize],
                Op::Floor => regs[dst] = regs[ins.a as usize].floor(),
                Op::SampledField => {
                    let base = (ins.imm & FBM_TERRAIN_BASE_MASK) as usize;
                    let z = (ins.imm >> 16) as usize;
                    let point = Vec3::new(regs[ins.a as usize], regs[ins.b as usize], regs[z]);
                    regs[dst] = sampled_field::eval_packed(point, |i| self.constants[base + i]);
                }
                Op::FbmTerrain => {
                    let base = (ins.imm & FBM_TERRAIN_BASE_MASK) as usize;
                    let z = (ins.imm >> 16) as usize;
                    let terrain = crate::primitive::FbmTerrain::from_constants(
                        &self.constants[base..base + FBM_TERRAIN_PARAM_COUNT as usize],
                    );
                    regs[dst] = terrain.eval(Vec3::new(
                        regs[ins.a as usize],
                        regs[ins.b as usize],
                        regs[z],
                    ));
                }
            }
        }

        regs[self.output as usize]
    }

    /// Evaluate the tape over the given input box. The returned interval is a
    /// conservative enclosure of every point evaluation in the box.
    pub fn eval_interval(&self, bounds: [Interval; 3]) -> Interval {
        let mut regs = vec![Interval::point(0.0); self.registers as usize];
        self.eval_interval_into(bounds, &mut regs)
    }

    /// Evaluate the tape over the given input box into a caller-provided
    /// scratch buffer. `regs.len()` must be at least [`Tape::register_count`].
    ///
    /// The brickmap planner prunes hundreds of thousands of bricks and reuses
    /// one buffer instead of allocating per query.
    pub fn eval_interval_into(&self, bounds: [Interval; 3], regs: &mut [Interval]) -> Interval {
        debug_assert!(regs.len() >= self.registers as usize);
        for ins in &self.instrs {
            let a = || regs[ins.a as usize];
            let b = || regs[ins.b as usize];
            let value = match ins.op {
                Op::InputX => bounds[0],
                Op::InputY => bounds[1],
                Op::InputZ => bounds[2],
                Op::Const => Interval::point(self.constants[ins.imm as usize]),
                Op::Add => a().add(b()),
                Op::Sub => a().sub(b()),
                Op::Mul => a().mul(b()),
                Op::Div => a().div(b()),
                Op::Neg => a().neg(),
                Op::Abs => a().abs(),
                Op::Sqrt => a().sqrt(),
                Op::Square => a().square(),
                Op::Min => Interval::new(a().lo.min(b().lo), a().hi.min(b().hi)),
                Op::Max => Interval::new(a().lo.max(b().lo), a().hi.max(b().hi)),
                Op::SmoothMin => {
                    let k = self.constants[ins.imm as usize];
                    Interval::new(smooth_min(a().lo, b().lo, k), smooth_min(a().hi, b().hi, k))
                }
                Op::SmoothMax => {
                    let k = self.constants[ins.imm as usize];
                    Interval::new(smooth_max(a().lo, b().lo, k), smooth_max(a().hi, b().hi, k))
                }
                Op::Copy => a(),
                Op::Floor => Interval::new(a().lo.floor(), a().hi.floor()),
                Op::SampledField => {
                    let base = (ins.imm & FBM_TERRAIN_BASE_MASK) as usize;
                    let coords = [
                        regs[ins.a as usize],
                        regs[ins.b as usize],
                        regs[(ins.imm >> 16) as usize],
                    ];
                    if coords.iter().all(Interval::is_finite) {
                        let [x, y, z] = coords;
                        let bounds = Aabb {
                            min: Vec3::new(x.lo, y.lo, z.lo),
                            max: Vec3::new(x.hi, y.hi, z.hi),
                        };
                        sampled_field::packed_interval(&bounds, |i| self.constants[base + i])
                    } else {
                        Interval::infinite()
                    }
                }
                Op::FbmTerrain => {
                    let base = (ins.imm & FBM_TERRAIN_BASE_MASK) as usize;
                    let z = (ins.imm >> 16) as usize;
                    let terrain = crate::primitive::FbmTerrain::from_constants(
                        &self.constants[base..base + FBM_TERRAIN_PARAM_COUNT as usize],
                    );
                    let (x, y, w) = (a(), b(), regs[z]);
                    let domain = crate::math::Aabb::new(
                        Vec3::new(x.lo, y.lo, w.lo),
                        Vec3::new(x.hi, y.hi, w.hi),
                    );
                    terrain.interval(&domain)
                }
            };
            regs[ins.dst as usize] = value;
        }
        regs[self.output as usize]
    }

    /// Check register bounds, constant indices, and read-before-write.
    ///
    /// A valid tape is a straight-line SSA program, but register reuse means it is
    /// not strictly SSA; this validator checks the dataflow property that matters.
    pub fn validate(&self) -> Result<(), TapeError> {
        let mut defined = vec![false; self.registers as usize];

        for (pc, ins) in self.instrs.iter().enumerate() {
            let check_reg = |reg: Reg| -> Result<(), TapeError> {
                if reg >= self.registers {
                    Err(TapeError::RegisterOutOfRange {
                        pc,
                        reg,
                        registers: self.registers,
                    })
                } else {
                    Ok(())
                }
            };
            let check_defined = |reg: Reg| -> Result<(), TapeError> {
                if !defined[reg as usize] {
                    Err(TapeError::ReadBeforeWrite { pc, reg })
                } else {
                    Ok(())
                }
            };
            let check_imm = |imm: u32| -> Result<(), TapeError> {
                if imm as usize >= self.constants.len() {
                    Err(TapeError::ConstantOutOfRange {
                        pc,
                        index: imm,
                        constants: self.constants.len(),
                    })
                } else {
                    Ok(())
                }
            };

            check_reg(ins.dst)?;
            match ins.op {
                Op::InputX | Op::InputY | Op::InputZ => {}
                Op::Const => check_imm(ins.imm)?,
                Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Div
                | Op::Min
                | Op::Max
                | Op::SmoothMin
                | Op::SmoothMax => {
                    check_reg(ins.a)?;
                    check_reg(ins.b)?;
                    check_defined(ins.a)?;
                    check_defined(ins.b)?;
                    if matches!(ins.op, Op::SmoothMin | Op::SmoothMax) {
                        check_imm(ins.imm)?;
                    }
                }
                Op::Neg | Op::Abs | Op::Sqrt | Op::Square | Op::Copy | Op::Floor => {
                    check_reg(ins.a)?;
                    check_defined(ins.a)?;
                }
                Op::FbmTerrain | Op::SampledField => {
                    let z = (ins.imm >> 16) as Reg;
                    check_reg(ins.a)?;
                    check_reg(ins.b)?;
                    check_reg(z)?;
                    check_defined(ins.a)?;
                    check_defined(ins.b)?;
                    check_defined(z)?;
                    let base = ins.imm & FBM_TERRAIN_BASE_MASK;
                    let count = if ins.op == Op::SampledField {
                        check_imm(base)?;
                        if self.constants[base as usize] == 0.0 {
                            check_imm(base + 2)?;
                        }
                        sampled_field::packed_block_len(|i| self.constants[base as usize + i])
                            as u32
                    } else {
                        FBM_TERRAIN_PARAM_COUNT
                    };
                    if base + count > self.constants.len() as u32 {
                        return Err(TapeError::ConstantOutOfRange {
                            pc,
                            index: base,
                            constants: self.constants.len(),
                        });
                    }
                }
            }
            defined[ins.dst as usize] = true;
        }

        if self.output >= self.registers || !defined[self.output as usize] {
            return Err(TapeError::OutputUndefined {
                output: self.output,
            });
        }
        Ok(())
    }
}

pub struct TapeBuilder {
    instrs: Vec<Instr>,
    constants: Vec<f64>,
    constant_map: HashMap<u64, u32>,
    free: Vec<Reg>,
    in_use: Vec<bool>,
    next: u16,
}

impl TapeBuilder {
    pub fn new() -> Result<Self, CompileError> {
        let mut builder = Self {
            instrs: Vec::with_capacity(64),
            constants: Vec::with_capacity(16),
            constant_map: HashMap::new(),
            free: Vec::new(),
            in_use: Vec::with_capacity(32),
            next: 0,
        };

        // Pinned input registers: 0 = x, 1 = y, 2 = z.
        for op in [Op::InputX, Op::InputY, Op::InputZ] {
            let dst = builder.alloc()?;
            builder.instrs.push(Instr {
                op,
                dst,
                a: 0,
                b: 0,
                imm: 0,
            });
        }
        Ok(builder)
    }

    pub fn inputs(&self) -> [Reg; 3] {
        [0, 1, 2]
    }

    fn alloc(&mut self) -> Result<Reg, CompileError> {
        if let Some(reg) = self.free.pop() {
            self.in_use[reg as usize] = true;
            return Ok(reg);
        }
        if self.next == u16::MAX {
            return Err(CompileError::TooManyRegisters);
        }
        let reg = self.next;
        self.next += 1;
        self.in_use.push(true);
        Ok(reg)
    }

    fn free(&mut self, reg: Reg) {
        if reg < 3 {
            return; // pinned input registers
        }
        let idx = reg as usize;
        if idx < self.in_use.len() && self.in_use[idx] {
            self.in_use[idx] = false;
            self.free.push(reg);
        }
    }

    fn emit(&mut self, op: Op, a: Reg, b: Reg, imm: u32) -> Result<Reg, CompileError> {
        let dst = self.alloc()?;
        self.instrs.push(Instr { op, dst, a, b, imm });
        Ok(dst)
    }

    pub fn binary(&mut self, op: Op, a: Reg, b: Reg) -> Result<Reg, CompileError> {
        let dst = self.emit(op, a, b, 0)?;
        self.free(a);
        if b != a {
            self.free(b);
        }
        Ok(dst)
    }

    fn binary_imm(&mut self, op: Op, a: Reg, b: Reg, imm: u32) -> Result<Reg, CompileError> {
        let dst = self.emit(op, a, b, imm)?;
        self.free(a);
        if b != a {
            self.free(b);
        }
        Ok(dst)
    }

    pub fn unary(&mut self, op: Op, a: Reg) -> Result<Reg, CompileError> {
        let dst = self.emit(op, a, 0, 0)?;
        self.free(a);
        Ok(dst)
    }

    pub fn copy(&mut self, a: Reg) -> Result<Reg, CompileError> {
        self.emit(Op::Copy, a, 0, 0)
    }

    pub fn constant_index(&mut self, value: f64) -> Result<u32, CompileError> {
        if !value.is_finite() {
            return Err(CompileError::Scene(SceneError::NonFinite("constant")));
        }
        let value = if value == 0.0 { 0.0 } else { value };
        let key = value.to_bits();
        if let Some(&index) = self.constant_map.get(&key) {
            return Ok(index);
        }
        let index = self.constants.len() as u32;
        if index == u32::MAX {
            return Err(CompileError::TooManyRegisters);
        }
        self.constants.push(value);
        self.constant_map.insert(key, index);
        Ok(index)
    }

    pub fn const_reg(&mut self, value: f64) -> Result<Reg, CompileError> {
        let index = self.constant_index(value)?;
        self.emit(Op::Const, 0, 0, index)
    }

    /// Append a contiguous parameter block and return its first index.
    ///
    /// Unlike [`Self::constant_index`] this never deduplicates: an instruction
    /// that reads `count` consecutive constants needs the block to stay
    /// contiguous.
    pub fn constant_block(&mut self, values: &[f64]) -> Result<u32, CompileError> {
        if values.len() > FBM_TERRAIN_BASE_MASK as usize {
            return Err(CompileError::TooManyConstants);
        }
        for value in values {
            if !value.is_finite() {
                return Err(CompileError::Scene(SceneError::NonFinite(
                    "tape parameter constant",
                )));
            }
        }
        let base = self.constants.len() as u32;
        if base + values.len() as u32 > FBM_TERRAIN_BASE_MASK {
            return Err(CompileError::TooManyConstants);
        }
        self.constants.extend_from_slice(values);
        Ok(base)
    }

    pub fn finish(self, output: Reg) -> Result<Tape, CompileError> {
        if output >= self.next {
            return Err(CompileError::InvalidTape(
                "output register is outside the register file".to_string(),
            ));
        }
        let tape = Tape {
            instrs: self.instrs,
            constants: self.constants,
            registers: self.next,
            output,
        };
        tape.validate()
            .map_err(|e| CompileError::InvalidTape(e.to_string()))?;
        Ok(tape)
    }
}

/// Lower a validated scene graph to a tape.
pub fn compile(scene: &Node) -> Result<Tape, CompileError> {
    scene.validate()?;
    let mut compiler = Compiler {
        builder: TapeBuilder::new()?,
        field_offsets: HashMap::new(),
    };
    let point = compiler.builder.inputs();
    let output = compiler.node(scene, Mat4::IDENTITY, point)?;
    compiler.builder.finish(output)
}

struct Compiler {
    builder: TapeBuilder,
    field_offsets: HashMap<[u64; 4], u32>,
}

impl Compiler {
    fn node(&mut self, node: &Node, ctx: Mat4, point: [Reg; 3]) -> Result<Reg, CompileError> {
        match node {
            Node::Primitive(primitive) => {
                let q = self.primitive_point(&ctx, point)?;
                self.primitive(primitive, q)
            }
            Node::Deform { .. } => {
                // Consecutive part Grabs share one point register triple.
                // Keep the caller's point alive for sibling operands.
                let mut q = self.transform_point(&ctx, point)?;
                let mut current = node;
                while let Node::Deform { field, child } = current {
                    if field.bricks().next().is_some() {
                        return Err(CompileError::InvalidTape(
                            "sampled deformation requires a clipmap edit corpus".into(),
                        ));
                    }
                    for warp in field.recent().iter().rev() {
                        let mapped = self.warp_point(q, warp)?;
                        if q != point {
                            for reg in q {
                                self.builder.free(reg);
                            }
                        }
                        q = mapped;
                    }
                    current = child;
                }
                let result = self.node(current, Mat4::IDENTITY, q);
                if q != point {
                    for reg in q {
                        self.builder.free(reg);
                    }
                }
                result
            }
            Node::Transform { transform, child } => {
                let inv = transform.to_mat4().inverse();
                // child_world_to_local = inverse(local_to_world) * parent_world_to_local
                self.node(child, inv * ctx, point)
            }
            Node::Union(children) => {
                let mut iter = children.iter();
                let first = iter
                    .next()
                    .ok_or(CompileError::Scene(SceneError::EmptyCsg("union")))?;
                let mut acc = self.node(first, ctx, point)?;
                for child in iter {
                    let r = self.node(child, ctx, point)?;
                    acc = self.builder.binary(Op::Min, acc, r)?;
                }
                Ok(acc)
            }
            Node::Intersection(children) => {
                let mut iter = children.iter();
                let first = iter
                    .next()
                    .ok_or(CompileError::Scene(SceneError::EmptyCsg("intersection")))?;
                let mut acc = self.node(first, ctx, point)?;
                for child in iter {
                    let r = self.node(child, ctx, point)?;
                    acc = self.builder.binary(Op::Max, acc, r)?;
                }
                Ok(acc)
            }
            Node::Difference { a, b } => {
                let a = self.node(a, ctx, point)?;
                let b = self.node(b, ctx, point)?;
                let nb = self.builder.unary(Op::Neg, b)?;
                self.builder.binary(Op::Max, a, nb)
            }
            Node::SmoothUnion { a, b, k } => {
                let a = self.node(a, ctx, point)?;
                let b = self.node(b, ctx, point)?;
                self.smooth(Op::SmoothMin, a, b, *k)
            }
            Node::SmoothIntersection { a, b, k } => {
                let a = self.node(a, ctx, point)?;
                let b = self.node(b, ctx, point)?;
                self.smooth(Op::SmoothMax, a, b, *k)
            }
            Node::SmoothDifference { a, b, k } => {
                let a = self.node(a, ctx, point)?;
                let b = self.node(b, ctx, point)?;
                let nb = self.builder.unary(Op::Neg, b)?;
                self.smooth(Op::SmoothMax, a, nb, *k)
            }
            Node::Offset { child, distance } => {
                let child = self.node(child, ctx, point)?;
                self.sub_const(child, *distance)
            }
            Node::Shell { child, thickness } => {
                let child = self.node(child, ctx, point)?;
                let abs = self.builder.unary(Op::Abs, child)?;
                self.sub_const(abs, *thickness)
            }
            Node::ScaleExact { scale, child } => {
                // p_local = p / s, f = |s| * child(p_local): the exact SDF of
                // the scaled shape, so the Lipschitz bound does not grow.
                let p_owned = ctx != Mat4::IDENTITY;
                let p = if p_owned {
                    self.transform_point(&ctx, point)?
                } else {
                    point
                };
                let scale_reg = self.builder.const_reg(*scale)?;
                let mut q = [0; 3];
                for axis in 0..3 {
                    q[axis] = self.builder.emit(Op::Div, p[axis], scale_reg, 0)?;
                }
                self.builder.free(scale_reg);
                if p_owned {
                    for reg in p {
                        self.builder.free(reg);
                    }
                }

                let result = self.node(child, Mat4::IDENTITY, q)?;
                for reg in q {
                    self.builder.free(reg);
                }

                let scale_reg = self.builder.const_reg(*scale)?;
                self.builder.binary(Op::Mul, result, scale_reg)
            }
            Node::Repeat { cell, count, child } => {
                // The repeat cell is defined in the node's local space, so
                // first map the current point into that space.
                let p_owned = ctx != Mat4::IDENTITY;
                let p = if p_owned {
                    self.transform_point(&ctx, point)?
                } else {
                    point
                };
                let q = self.repeat_point(p, *cell, *count)?;
                let result = self.node(child, Mat4::IDENTITY, q);
                for reg in q {
                    self.builder.free(reg);
                }
                if p_owned {
                    for reg in p {
                        self.builder.free(reg);
                    }
                }
                result
            }
            Node::Mirror { symmetry, child } => {
                let p_owned = ctx != Mat4::IDENTITY;
                let p = if p_owned {
                    self.transform_point(&ctx, point)?
                } else {
                    point
                };
                let mut q = [0; 3];
                for axis in 0..3 {
                    q[axis] = if symmetry.axes() & (1 << axis) != 0 {
                        let origin = symmetry.origin()[axis];
                        if origin == 0.0 {
                            self.builder.emit(Op::Abs, p[axis], 0, 0)?
                        } else {
                            let offset = self.builder.const_reg(origin)?;
                            let shifted = self.builder.emit(Op::Sub, p[axis], offset, 0)?;
                            self.builder.free(offset);
                            let folded = self.builder.unary(Op::Abs, shifted)?;
                            self.add_const(folded, origin)?
                        }
                    } else {
                        self.builder.copy(p[axis])?
                    };
                }
                let result = self.node(child, Mat4::IDENTITY, q);
                for reg in q {
                    self.builder.free(reg);
                }
                if p_owned {
                    for reg in p {
                        self.builder.free(reg);
                    }
                }
                result
            }
            Node::RepeatMod { cell, child } => {
                // Same addressing as `Repeat`, but every coordinate wraps
                // instead of clamping, so the tiling is unbounded.
                let p_owned = ctx != Mat4::IDENTITY;
                let p = if p_owned {
                    self.transform_point(&ctx, point)?
                } else {
                    point
                };
                let q = self.repeat_mod_point(p, *cell)?;
                let result = self.node(child, Mat4::IDENTITY, q);
                for reg in q {
                    self.builder.free(reg);
                }
                if p_owned {
                    for reg in p {
                        self.builder.free(reg);
                    }
                }
                result
            }
        }
    }

    fn smooth(&mut self, op: Op, a: Reg, b: Reg, k: f64) -> Result<Reg, CompileError> {
        let imm = self.builder.constant_index(k)?;
        self.builder.binary_imm(op, a, b, imm)
    }

    /// Prepare the point registers for a primitive.
    ///
    /// Pinned input registers can be shared by every sibling. Registers
    /// produced by a repeat must be copied because the primitive consumes its
    /// inputs and the siblings still need the original point.
    fn primitive_point(&mut self, ctx: &Mat4, point: [Reg; 3]) -> Result<[Reg; 3], CompileError> {
        if *ctx == Mat4::IDENTITY {
            if point.iter().all(|&reg| reg < 3) {
                return Ok(point);
            }
            return Ok([
                self.builder.copy(point[0])?,
                self.builder.copy(point[1])?,
                self.builder.copy(point[2])?,
            ]);
        }

        self.transform_point(ctx, point)
    }

    // Lower the same compact falloff as Warp::map. All reflected lobes
    // evaluate at the original point, then contribute to one displacement.
    fn warp_point(&mut self, p: [Reg; 3], warp: &crate::Warp) -> Result<[Reg; 3], CompileError> {
        use crate::WarpKind;
        let mut q = [
            self.builder.copy(p[0])?,
            self.builder.copy(p[1])?,
            self.builder.copy(p[2])?,
        ];
        for lobe in warp.lobes() {
            let mut v = [0; 3];
            let mut r2 = self.builder.const_reg(0.)?;
            for i in 0..3 {
                let x = self.builder.copy(p[i])?;
                v[i] = self.sub_const(x, lobe.center()[i])?;
                let x2 = self.builder.emit(Op::Square, v[i], 0, 0)?;
                r2 = self.builder.binary(Op::Add, r2, x2)?;
            }
            let radius = self.builder.const_reg(lobe.radius().powi(2))?;
            let t2 = self.builder.binary(Op::Div, r2, radius)?;
            let one = self.builder.const_reg(1.)?;
            let w = self.builder.binary(Op::Sub, one, t2)?;
            let w = self.max0(w)?;
            let mut weight = self.builder.unary(Op::Square, w)?;
            if let WarpKind::Pinch { normal, strength } = lobe.kind() {
                let s = self.builder.const_reg(strength)?;
                weight = self.builder.binary(Op::Mul, weight, s)?;
                let [x, y, z] = [
                    self.builder.copy(v[0])?,
                    self.builder.copy(v[1])?,
                    self.builder.copy(v[2])?,
                ];
                let depth = self.dot3(x, y, z, normal.x, normal.y, normal.z)?;
                for i in 0..3 {
                    let c = self.builder.const_reg(normal[i])?;
                    let offset = self.builder.emit(Op::Mul, c, depth, 0)?;
                    self.builder.free(c);
                    v[i] = self.builder.binary(Op::Sub, v[i], offset)?;
                }
                self.builder.free(depth);
            }
            for i in 0..3 {
                if let WarpKind::Grab { delta } = lobe.kind() {
                    self.builder.free(v[i]);
                    v[i] = self.builder.const_reg(-delta[i])?;
                }
                let delta = self.builder.emit(Op::Mul, v[i], weight, 0)?;
                self.builder.free(v[i]);
                q[i] = self.builder.binary(Op::Add, q[i], delta)?;
            }
            self.builder.free(weight);
        }
        Ok(q)
    }

    fn transform_point(&mut self, ctx: &Mat4, point: [Reg; 3]) -> Result<[Reg; 3], CompileError> {
        if *ctx == Mat4::IDENTITY {
            return Ok(point);
        }

        let [px, py, pz] = point;
        let x = self.linear_combine(
            &[(ctx.x_axis.x, px), (ctx.y_axis.x, py), (ctx.z_axis.x, pz)],
            ctx.w_axis.x,
        )?;
        let y = self.linear_combine(
            &[(ctx.x_axis.y, px), (ctx.y_axis.y, py), (ctx.z_axis.y, pz)],
            ctx.w_axis.y,
        )?;
        let z = self.linear_combine(
            &[(ctx.x_axis.z, px), (ctx.y_axis.z, py), (ctx.z_axis.z, pz)],
            ctx.w_axis.z,
        )?;
        Ok([x, y, z])
    }

    /// Build `p - clamp(floor(p/cell + 0.5), -half, half) * cell` per axis.
    fn repeat_point(
        &mut self,
        p: [Reg; 3],
        cell: Vec3,
        count: [u32; 3],
    ) -> Result<[Reg; 3], CompileError> {
        let cells = [cell.x, cell.y, cell.z];
        let mut q = [0; 3];

        for axis in 0..3 {
            let n = count[axis];
            if n <= 1 {
                // Still copy so the returned point is owned by this repeat.
                q[axis] = self.builder.copy(p[axis])?;
                continue;
            }

            let half = (n as f64 - 1.0) * 0.5;
            let cell_reg = self.builder.const_reg(cells[axis])?;
            let scaled = self.builder.emit(Op::Div, p[axis], cell_reg, 0)?;
            self.builder.free(cell_reg);

            let shifted = self.add_const(scaled, 0.5)?;
            let floored = self.builder.unary(Op::Floor, shifted)?;
            let clamped = self.clamp_const(floored, -half, half)?;

            let cell_reg = self.builder.const_reg(cells[axis])?;
            let offset = self.builder.emit(Op::Mul, clamped, cell_reg, 0)?;
            self.builder.free(clamped);
            self.builder.free(cell_reg);

            let coord = self.builder.emit(Op::Sub, p[axis], offset, 0)?;
            self.builder.free(offset);
            q[axis] = coord;
        }

        Ok(q)
    }

    /// Wrap `p` into the periodic cell spanned by `cell`.
    ///
    /// `q = p - cell * floor(p / cell + 0.5)`, the standard `mod` domain
    /// repetition. Distances stay in the child's local units.
    fn repeat_mod_point(&mut self, p: [Reg; 3], cell: Vec3) -> Result<[Reg; 3], CompileError> {
        let cells = [cell.x, cell.y, cell.z];
        let mut q = [0; 3];

        for axis in 0..3 {
            let cell_reg = self.builder.const_reg(cells[axis])?;
            let scaled = self.builder.emit(Op::Div, p[axis], cell_reg, 0)?;
            self.builder.free(cell_reg);

            let shifted = self.add_const(scaled, 0.5)?;
            let floored = self.builder.unary(Op::Floor, shifted)?;

            let cell_reg = self.builder.const_reg(cells[axis])?;
            let offset = self.builder.emit(Op::Mul, floored, cell_reg, 0)?;
            self.builder.free(floored);
            self.builder.free(cell_reg);

            let coord = self.builder.emit(Op::Sub, p[axis], offset, 0)?;
            self.builder.free(offset);
            q[axis] = coord;
        }

        Ok(q)
    }

    fn clamp_const(&mut self, value: Reg, lo: f64, hi: f64) -> Result<Reg, CompileError> {
        let lo_reg = self.builder.const_reg(lo)?;
        let maxed = self.builder.binary(Op::Max, value, lo_reg)?;
        let hi_reg = self.builder.const_reg(hi)?;
        self.builder.binary(Op::Min, maxed, hi_reg)
    }

    fn linear_combine(&mut self, terms: &[(f64, Reg)], constant: f64) -> Result<Reg, CompileError> {
        let mut acc: Option<Reg> = None;
        for &(coefficient, reg) in terms {
            if coefficient == 0.0 {
                continue;
            }
            // Keep `reg` alive: the same point is used by the other axes.
            let term = if coefficient == 1.0 {
                self.builder.emit(Op::Copy, reg, 0, 0)?
            } else {
                let c = self.builder.const_reg(coefficient)?;
                let product = self.builder.emit(Op::Mul, reg, c, 0)?;
                self.builder.free(c);
                product
            };
            acc = Some(match acc {
                None => term,
                Some(prev) => self.builder.binary(Op::Add, prev, term)?,
            });
        }

        match acc {
            Some(prev) if constant != 0.0 => self.add_const(prev, constant),
            Some(prev) => Ok(prev),
            None => self.builder.const_reg(constant),
        }
    }

    fn primitive(&mut self, primitive: &Primitive, q: [Reg; 3]) -> Result<Reg, CompileError> {
        match *primitive {
            Primitive::Sphere { radius } => {
                let d = self.length3(q[0], q[1], q[2])?;
                self.sub_const(d, radius)
            }
            Primitive::Capsule { a, b, radius } => {
                let ba = b - a;
                let denom = ba.length_squared();
                if denom <= 1e-24 {
                    // Coincident endpoints are a sphere; avoid dividing by zero.
                    let dx = self.sub_const(q[0], a.x)?;
                    let dy = self.sub_const(q[1], a.y)?;
                    let dz = self.sub_const(q[2], a.z)?;
                    let d = self.length3(dx, dy, dz)?;
                    return self.sub_const(d, radius);
                }

                // pa = q - a
                let pa = [
                    self.sub_const(q[0], a.x)?,
                    self.sub_const(q[1], a.y)?,
                    self.sub_const(q[2], a.z)?,
                ];
                // h = clamp(dot(pa, ba) / dot(ba, ba), 0, 1). dot3 consumes its
                // operands, so give it copies while pa stays live.
                let cx = self.builder.copy(pa[0])?;
                let cy = self.builder.copy(pa[1])?;
                let cz = self.builder.copy(pa[2])?;
                let dot = self.dot3(cx, cy, cz, ba.x, ba.y, ba.z)?;
                let inv = self.builder.const_reg(1.0 / denom)?;
                let h = self.builder.binary(Op::Mul, dot, inv)?;
                let h = self.clamp_const(h, 0.0, 1.0)?;

                // q - (a + ba * h)
                let mut off = [0u16; 3];
                for axis in 0..3 {
                    let c = self.builder.const_reg([ba.x, ba.y, ba.z][axis])?;
                    let scaled = self.builder.emit(Op::Mul, h, c, 0)?;
                    self.builder.free(c);
                    off[axis] = self.builder.binary(Op::Sub, pa[axis], scaled)?;
                }
                self.builder.free(h);
                let d = self.length3(off[0], off[1], off[2])?;
                self.sub_const(d, radius)
            }
            Primitive::RoundedBox {
                half_extents,
                rounding,
            } => {
                let ax_abs = self.builder.unary(Op::Abs, q[0])?;
                let ax = self.sub_const(ax_abs, half_extents.x - rounding)?;
                let ay_abs = self.builder.unary(Op::Abs, q[1])?;
                let ay = self.sub_const(ay_abs, half_extents.y - rounding)?;
                let az_abs = self.builder.unary(Op::Abs, q[2])?;
                let az = self.sub_const(az_abs, half_extents.z - rounding)?;

                // inside = min(max(ax, ay, az), 0)
                let cax = self.builder.copy(ax)?;
                let cay = self.builder.copy(ay)?;
                let caz = self.builder.copy(az)?;
                let max_xyz = self.max3(cax, cay, caz)?;
                let inside = self.min0(max_xyz)?;

                // outside = length(max(ax, 0), max(ay, 0), max(az, 0))
                let ox = self.max0(ax)?;
                let oy = self.max0(ay)?;
                let oz = self.max0(az)?;
                let outside = self.length3(ox, oy, oz)?;

                let d = self.builder.binary(Op::Add, outside, inside)?;
                self.sub_const(d, rounding)
            }
            Primitive::Cylinder {
                radius,
                half_height,
            } => {
                let dx_len = self.length2(q[0], q[2])?;
                let dx = self.sub_const(dx_len, radius)?;
                let dy_abs = self.builder.unary(Op::Abs, q[1])?;
                let dy = self.sub_const(dy_abs, half_height)?;

                let cdx = self.builder.copy(dx)?;
                let cdy = self.builder.copy(dy)?;
                let max_xy = self.max2(cdx, cdy)?;
                let inside = self.min0(max_xy)?;

                let ox = self.max0(dx)?;
                let oy = self.max0(dy)?;
                let outside = self.length2(ox, oy)?;

                self.builder.binary(Op::Add, outside, inside)
            }
            Primitive::Torus { major, minor } => {
                let qxz_len = self.length2(q[0], q[2])?;
                let qx = self.sub_const(qxz_len, major)?;
                let d = self.length2(qx, q[1])?;
                self.sub_const(d, minor)
            }
            Primitive::Plane { normal, offset } => {
                let d = self.dot3(q[0], q[1], q[2], normal.x, normal.y, normal.z)?;
                self.sub_const(d, offset)
            }
            Primitive::Slab { axis, half_width } => {
                let abs = self.builder.unary(Op::Abs, q[axis as usize])?;
                self.sub_const(abs, half_width)
            }
            Primitive::FbmTerrain(terrain) => {
                let base = self.builder.constant_block(&terrain.constants())?;
                self.sample_at(Op::FbmTerrain, q, base)
            }
            Primitive::SampledField(field) => {
                let identity = field.identity();
                let base = if let Some(&base) = self.field_offsets.get(&identity) {
                    base
                } else {
                    let base = self.builder.constant_block(&field.constants())?;
                    self.field_offsets.insert(identity, base);
                    base
                };
                self.sample_at(Op::SampledField, q, base)
            }
        }
    }

    fn sample_at(&mut self, op: Op, point: [Reg; 3], base: u32) -> Result<Reg, CompileError> {
        // The z register rides in the high half of the two-word instruction's immediate.
        if point[2] > 0xFF {
            return Err(CompileError::InvalidTape(
                "point register does not fit the 8-bit instruction packing".to_string(),
            ));
        }
        let imm = base | (u32::from(point[2]) << 16);
        let dst = self.builder.emit(op, point[0], point[1], imm)?;
        for reg in point {
            self.builder.free(reg);
        }
        Ok(dst)
    }

    fn length2(&mut self, x: Reg, y: Reg) -> Result<Reg, CompileError> {
        let xx = self.builder.unary(Op::Square, x)?;
        let yy = self.builder.unary(Op::Square, y)?;
        let sum = self.builder.binary(Op::Add, xx, yy)?;
        self.builder.unary(Op::Sqrt, sum)
    }

    fn length3(&mut self, x: Reg, y: Reg, z: Reg) -> Result<Reg, CompileError> {
        let xx = self.builder.unary(Op::Square, x)?;
        let yy = self.builder.unary(Op::Square, y)?;
        let zz = self.builder.unary(Op::Square, z)?;
        let sum = self.builder.binary(Op::Add, xx, yy)?;
        let sum = self.builder.binary(Op::Add, sum, zz)?;
        self.builder.unary(Op::Sqrt, sum)
    }

    fn dot3(
        &mut self,
        x: Reg,
        y: Reg,
        z: Reg,
        nx: f64,
        ny: f64,
        nz: f64,
    ) -> Result<Reg, CompileError> {
        let tx = {
            let c = self.builder.const_reg(nx)?;
            self.builder.binary(Op::Mul, x, c)?
        };
        let ty = {
            let c = self.builder.const_reg(ny)?;
            self.builder.binary(Op::Mul, y, c)?
        };
        let tz = {
            let c = self.builder.const_reg(nz)?;
            self.builder.binary(Op::Mul, z, c)?
        };
        let sum = self.builder.binary(Op::Add, tx, ty)?;
        self.builder.binary(Op::Add, sum, tz)
    }

    fn max2(&mut self, a: Reg, b: Reg) -> Result<Reg, CompileError> {
        self.builder.binary(Op::Max, a, b)
    }

    fn max3(&mut self, a: Reg, b: Reg, c: Reg) -> Result<Reg, CompileError> {
        let ab = self.max2(a, b)?;
        self.max2(ab, c)
    }

    fn max0(&mut self, a: Reg) -> Result<Reg, CompileError> {
        let zero = self.builder.const_reg(0.0)?;
        self.builder.binary(Op::Max, a, zero)
    }

    fn min0(&mut self, a: Reg) -> Result<Reg, CompileError> {
        let zero = self.builder.const_reg(0.0)?;
        self.builder.binary(Op::Min, a, zero)
    }

    fn sub_const(&mut self, a: Reg, c: f64) -> Result<Reg, CompileError> {
        let cr = self.builder.const_reg(c)?;
        self.builder.binary(Op::Sub, a, cr)
    }

    fn add_const(&mut self, a: Reg, c: f64) -> Result<Reg, CompileError> {
        let cr = self.builder.const_reg(c)?;
        self.builder.binary(Op::Add, a, cr)
    }
}
