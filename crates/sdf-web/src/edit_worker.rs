//! Message-based edit planning. The worker owns its Wasm memory and warm
//! planner. The main thread keeps revision admission, atlas slots, and WebGPU.

use std::{cell::RefCell, rc::Rc, sync::Arc, time::Duration};

use js_sys::{Array, Float64Array};
use sdf_core::{
    EditList, EditOp, Node, Primitive, Vec3,
    brickmap::{BRICK_GRID, BrickmapDomain},
    clipmap_stream::{
        ClipmapStream, PreparedBrick,
        edit_planning::{EditPlanRequest, EditPlanner},
    },
    math::Transform,
    revision::SceneRevision,
};
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{ErrorEvent, MessageEvent, Worker, WorkerOptions, WorkerType};
use web_time::Instant;

use crate::{perf::Perf, scenes::SceneId};

const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_SAFE_REVISION: u64 = (1 << 53) - 1;

#[derive(Default)]
struct Mailbox {
    ready: bool,
    ready_at: Option<f64>,
    error: Option<String>,
    reply: Option<(f64, Float64Array, f64)>,
}

/// Exactly one request can be in flight. Unavailable workers fall back to CPU
/// slices without invalidating the still-admitted revision.
pub struct BrowserEditWorker {
    worker: Worker,
    mailbox: Rc<RefCell<Mailbox>>,
    generated_base_len: usize,
    launched: Instant,
    warmup_start: Option<f64>,
    pending: Option<(u64, Instant, Option<f64>)>,
    disabled: bool,
    _message: Closure<dyn FnMut(MessageEvent)>,
    _error: Closure<dyn FnMut(ErrorEvent)>,
}

impl BrowserEditWorker {
    pub fn new(
        scene: SceneId,
        generated_base_len: usize,
        perf: Option<&Perf>,
        on_plan_ready: impl Fn() + 'static,
    ) -> Result<Self, JsValue> {
        let options = WorkerOptions::new();
        options.set_type(WorkerType::Module);
        let worker = Worker::new_with_options("edit_worker.js", &options)?;
        let mailbox = Rc::new(RefCell::new(Mailbox::default()));
        let messages = mailbox.clone();
        let message = Closure::new(move |event: MessageEvent| {
            let mut inbox = messages.borrow_mut();
            let data = event.data();
            if let Some(status) = data.as_string() {
                if status == "ready" {
                    inbox.ready = true;
                    inbox.ready_at = web_sys::window()
                        .and_then(|window| window.performance())
                        .map(|clock| clock.now());
                } else {
                    inbox.error = Some(status);
                }
            } else if let Ok(reply) = data.dyn_into::<Array>() {
                inbox.reply = reply
                    .get(0)
                    .as_f64()
                    .zip(reply.get(1).dyn_into::<Float64Array>().ok())
                    .zip(reply.get(2).as_f64())
                    .map(|((elapsed, plan), memory)| (elapsed, plan, memory));
                if inbox.reply.is_none() {
                    inbox.error = Some("malformed edit planner reply".into());
                } else {
                    drop(inbox);
                    on_plan_ready();
                }
            } else {
                inbox.error = Some("unexpected edit planner reply".into());
            }
        });
        let errors = mailbox.clone();
        let error = Closure::new(move |event: ErrorEvent| {
            errors.borrow_mut().error = Some(event.message());
        });
        worker.set_onmessage(Some(message.as_ref().unchecked_ref()));
        worker.set_onerror(Some(error.as_ref().unchecked_ref()));
        let state = Self {
            worker,
            mailbox,
            generated_base_len,
            launched: Instant::now(),
            warmup_start: perf.map(Perf::now),
            pending: None,
            disabled: false,
            _message: message,
            _error: error,
        };
        state
            .worker
            .post_message(&JsValue::from_str(scene.label()))?;
        Ok(state)
    }

    pub fn poll(&mut self, stream: &mut ClipmapStream, perf: Option<&Perf>) {
        if self.disabled {
            return;
        }
        let (ready, ready_at, error, reply) = {
            let mut inbox = self.mailbox.borrow_mut();
            (
                inbox.ready,
                inbox.ready_at.take(),
                inbox.error.take(),
                inbox.reply.take(),
            )
        };
        if let Some(error) = error {
            self.fallback(stream, perf, &error);
            return;
        }
        if !ready {
            if self.launched.elapsed() > TIMEOUT {
                self.fallback(stream, perf, "worker startup timed out");
            }
            return;
        }
        if let (Some(perf), Some(start), Some(end)) = (perf, self.warmup_start.take(), ready_at) {
            perf.span("edit-worker-warmup", start, end, &[]);
        }
        stream.set_external_edit_planning(true);
        if let Some((revision, sent, start)) = self.pending {
            if let Some((worker_ms, values, memory_bytes)) = reply {
                let decoded = decode_response(&values.to_vec());
                if let Ok((returned, bricks)) = decoded {
                    let count = bricks.len();
                    if returned == revision && stream.complete_edit_plan(revision, bricks) {
                        self.pending = None;
                        if let (Some(perf), Some(start)) = (perf, start) {
                            perf.span(
                                "edit-worker-plan",
                                start,
                                perf.now(),
                                &[
                                    ("revision", revision as f64),
                                    ("workerMs", worker_ms),
                                    ("replyBytes", f64::from(values.byte_length())),
                                    ("workerMemoryBytes", memory_bytes),
                                    ("bricks", count as f64),
                                ],
                            );
                        }
                        return;
                    }
                }
                self.fallback(stream, perf, "worker returned an invalid plan");
            } else if sent.elapsed() > TIMEOUT {
                self.fallback(stream, perf, "worker planning timed out");
            }
        }
    }

    pub fn submit(&mut self, stream: &mut ClipmapStream, perf: Option<&Perf>) {
        if self.disabled || self.pending.is_some() {
            return;
        }
        let Some(request) = stream.take_edit_plan_request() else {
            return;
        };
        let started = perf.map(Perf::now);
        let revision = request.revision.number;
        let result = encode_request(request, self.generated_base_len)
            .map_err(JsValue::from_str)
            .and_then(|values| {
                let payload = Float64Array::from(values.as_slice());
                let bytes = payload.byte_length();
                let transfer = Array::of1(&payload.buffer());
                self.worker
                    .post_message_with_transfer(&payload, &transfer)?;
                Ok(bytes)
            });
        match result {
            Ok(bytes) => {
                self.pending = Some((revision, Instant::now(), started));
                if let (Some(perf), Some(start)) = (perf, started) {
                    perf.span(
                        "edit-worker-submit",
                        start,
                        perf.now(),
                        &[
                            ("revision", revision as f64),
                            ("requestBytes", f64::from(bytes)),
                        ],
                    );
                }
            }
            Err(error) => {
                let reason = error.as_string().unwrap_or_else(|| format!("{error:?}"));
                self.fallback(stream, perf, &reason);
            }
        }
    }

    fn fallback(&mut self, stream: &mut ClipmapStream, perf: Option<&Perf>, reason: &str) {
        log::warn!("edit planner fell back to serial: {reason}");
        if let Some(perf) = perf {
            let end = perf.now();
            perf.span("edit-worker-fallback", end, end, &[]);
        }
        stream.set_external_edit_planning(false);
        self.worker.terminate();
        self.pending = None;
        self.disabled = true;
    }
}

impl Drop for BrowserEditWorker {
    fn drop(&mut self) {
        self.worker.set_onmessage(None);
        self.worker.set_onerror(None);
        self.worker.terminate();
    }
}

/// The worker reconstructs the generated world once and receives only the
/// authored sphere suffix and the current transaction's exact dirty cells.
#[wasm_bindgen]
pub struct BrowserPlanner {
    base: EditList,
    planner: EditPlanner,
}

#[wasm_bindgen]
impl BrowserPlanner {
    #[wasm_bindgen(constructor)]
    pub fn new(scene: &str) -> Result<BrowserPlanner, JsValue> {
        let id =
            SceneId::from_name(scene).ok_or_else(|| JsValue::from_str("unknown worker scene"))?;
        let loaded = crate::scenes::load(id).map_err(|error| JsValue::from_str(&error))?;
        Ok(Self {
            base: loaded.list,
            planner: EditPlanner::default(),
        })
    }

    pub fn plan(&mut self, values: &[f64]) -> Result<Float64Array, JsValue> {
        let request = decode_request(values, &self.base).map_err(JsValue::from_str)?;
        let revision = request.revision.number;
        let bricks = self
            .planner
            .plan(request)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        let output = encode_response(revision, bricks);
        Ok(Float64Array::from(output.as_slice()))
    }
}

fn encode_request(request: EditPlanRequest, generated: usize) -> Result<Vec<f64>, &'static str> {
    let revision = request.revision;
    if revision.number > MAX_SAFE_REVISION {
        return Err("revision exceeds wire range");
    }
    let mut data = vec![
        revision.number as f64,
        generated as f64,
        revision.base_len as f64,
        f64::from(request.alias_duplicates),
    ];
    encode_brush_suffix(&revision.list, generated, &mut data)?;
    data.push(request.targets.len() as f64);
    for (level, domain, cells) in request.targets {
        let origin = domain.origin();
        data.extend([
            level as f64,
            origin.x,
            origin.y,
            origin.z,
            domain.brick_size(),
            cells.len() as f64,
        ]);
        data.extend(cells.into_iter().map(f64::from));
    }
    Ok(data)
}

/// Shared wire representation used by the edit planner and detail checker.
pub fn encode_brush_suffix(
    list: &EditList,
    generated: usize,
    data: &mut Vec<f64>,
) -> Result<(), &'static str> {
    let suffix = list
        .edits()
        .get(generated..)
        .ok_or("invalid generated scene prefix")?;
    data.push(suffix.len() as f64);
    for edit in suffix {
        let (center, primitive) = brush_primitive(&edit.node)
            .ok_or("edit worker supports translated spheres and boxes")?;
        data.extend([
            f64::from(edit.op.kind()),
            edit.op.blend(),
            center.x,
            center.y,
            center.z,
        ]);
        match primitive {
            Primitive::Sphere { radius } => data.extend([0.0, *radius]),
            Primitive::RoundedBox {
                half_extents,
                rounding,
            } if *rounding == 0.0 => {
                data.push(1.0);
                data.extend(half_extents.to_array());
            }
            _ => return Err("unsupported brush primitive"),
        }
    }
    Ok(())
}

pub fn replay_brush_suffix(base: &EditList, words: &[f64]) -> Result<EditList, &'static str> {
    let mut words = Words(words);
    let list = decode_brush_suffix(&mut words, base)?;
    if !words.0.is_empty() {
        return Err("extra brush edit data");
    }
    Ok(list)
}

fn brush_primitive(node: &Node) -> Option<(Vec3, &Primitive)> {
    match node {
        Node::Primitive(primitive) => Some((Vec3::ZERO, primitive)),
        Node::Transform { transform, child }
            if *transform == Transform::from_translation(transform.translation) =>
        {
            match child.as_ref() {
                Node::Primitive(primitive) => Some((transform.translation, primitive)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn decode_brush_suffix(values: &mut Words<'_>, base: &EditList) -> Result<EditList, &'static str> {
    let count = values.count()?;
    let mut list = base.clone();
    for _ in 0..count {
        let kind = values.count()?;
        let k = values.number()?;
        let center = values.vec3()?;
        let node = match values.count()? {
            0 => Node::sphere(values.number()?),
            1 => Node::cuboid(values.vec3()?),
            _ => return Err("unsupported brush primitive"),
        };
        let op = match kind {
            0 => EditOp::Union,
            1 => EditOp::Subtract,
            3 => EditOp::SmoothUnion { k },
            4 => EditOp::SmoothSubtract { k },
            _ => return Err("unsupported brush operator"),
        };
        list.push(op, Node::translate(center, node));
    }
    Ok(list)
}

fn decode_request(values: &[f64], base: &EditList) -> Result<EditPlanRequest, &'static str> {
    let mut values = Words(values);
    let number = values.number()? as u64;
    let generated = values.count()?;
    let base_len = values.count()?;
    let alias_duplicates = values.number()? != 0.0;
    if generated != base.len() {
        return Err("worker scene prefix differs from the viewer");
    }
    let list = decode_brush_suffix(&mut values, base)?;
    if !(generated..=list.len()).contains(&base_len) {
        return Err("worker scene prefix differs from the viewer");
    }
    let count = values.count()?;
    let targets = (0..count)
        .map(|_| {
            let level = values.count()?;
            let origin = values.vec3()?;
            let brick_size = values.number()?;
            let domain = BrickmapDomain::new(origin, BRICK_GRID, brick_size)
                .map_err(|_| "invalid domain")?;
            let cells = values.ids()?;
            if cells.iter().any(|&cell| cell as usize >= domain.capacity()) {
                return Err("invalid dirty cell");
            }
            Ok((level, domain, cells))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if targets.is_empty() || !values.0.is_empty() {
        return Err("invalid worker request");
    }
    let revision = Arc::new(SceneRevision::build(
        number,
        list,
        base_len,
        Vec::new(),
        Vec::new(),
    ));
    Ok(EditPlanRequest {
        revision,
        targets,
        alias_duplicates,
    })
}

fn encode_response(revision: u64, bricks: Vec<PreparedBrick>) -> Vec<f64> {
    let mut values = vec![revision as f64];
    for brick in bricks {
        let (size, [x, y, z]) = brick.alias_of.unwrap_or((0, [0, 0, 0]));
        values.extend([
            brick.level as f64,
            f64::from(brick.cell),
            brick.bounds.0,
            brick.bounds.1,
            f64::from_bits(size),
            x as f64,
            y as f64,
            z as f64,
            brick.active.len() as f64,
        ]);
        values.extend(brick.active.into_iter().map(f64::from));
    }
    values
}

fn decode_response(values: &[f64]) -> Result<(u64, Vec<PreparedBrick>), &'static str> {
    let mut values = Words(values);
    let revision = values.number()? as u64;
    let mut bricks = Vec::new();
    while !values.0.is_empty() {
        let level = values.count()?;
        let cell = values.count()? as u32;
        let bounds = (values.number()?, values.number()?);
        let size = values.number()?.to_bits();
        let alias = values.vec3()?;
        let alias_of =
            (size != 0).then_some((size, [alias.x as i64, alias.y as i64, alias.z as i64]));
        let active = values.ids()?;
        bricks.push(PreparedBrick {
            level,
            cell,
            active,
            bounds,
            alias_of,
        });
    }
    Ok((revision, bricks))
}

struct Words<'a>(&'a [f64]);

impl Words<'_> {
    fn number(&mut self) -> Result<f64, &'static str> {
        let (value, rest) = self
            .0
            .split_first()
            .ok_or("truncated edit worker message")?;
        self.0 = rest;
        Ok(*value)
    }

    fn count(&mut self) -> Result<usize, &'static str> {
        let count = self.number()?;
        if count >= 0.0 && count <= f64::from(u32::MAX) && count.fract() == 0.0 {
            Ok(count as usize)
        } else {
            Err("invalid edit worker count")
        }
    }

    fn vec3(&mut self) -> Result<Vec3, &'static str> {
        Ok(Vec3::new(self.number()?, self.number()?, self.number()?))
    }

    fn ids(&mut self) -> Result<Vec<u32>, &'static str> {
        let count = self.count()?;
        let (items, rest) = self
            .0
            .split_at_checked(count)
            .ok_or("truncated edit worker ids")?;
        self.0 = rest;
        if items
            .iter()
            .any(|&id| !(0.0..=f64::from(u32::MAX)).contains(&id) || id.fract() != 0.0)
        {
            return Err("invalid edit worker id");
        }
        Ok(items.iter().map(|&id| id as u32).collect())
    }
}
