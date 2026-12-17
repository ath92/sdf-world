//! Message-based edit planning. The worker owns its Wasm memory and warm
//! planner. The main thread keeps revision admission, atlas slots, and WebGPU.

use std::{cell::RefCell, rc::Rc, sync::Arc, time::Duration};

use js_sys::{Array, Float64Array};
use sdf_core::{
    EditList, EditOp, Node, Primitive, Vec3,
    brickmap::{BRICK_GRID, BrickmapDomain},
    clipmap_stream::{
        ClipmapStream, PreparedBrick,
        edit_planning::{
            EditPlanRequest, EditPlanTarget, EditPlanner, KnownOccupancy, split_edit_request,
        },
    },
    math::Transform,
    revision::SceneRevision,
};
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{ErrorEvent, MessageEvent, Worker, WorkerOptions, WorkerType};
use web_time::Instant;

use crate::{perf::Perf, scenes::SceneId};
use sdf_core::platform::Platform;

const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_SAFE_REVISION: u64 = (1 << 53) - 1;
/// Upper bound on browser edit planners. Each worker owns a Wasm instance.
const MAX_EDIT_WORKERS: usize = 8;
/// Below this many target cells a sharded plan is not worth the extra messages.
const MIN_CELLS_PER_WORKER: usize = 256;

type WorkerReply = (f64, Float64Array, f64, Vec<f64>);

#[derive(Default)]
struct Mailbox {
    ready: bool,
    error: Option<String>,
    reply: Option<WorkerReply>,
}

struct WorkerSlot {
    worker: Worker,
    mailbox: Rc<RefCell<Mailbox>>,
    _message: Closure<dyn FnMut(MessageEvent)>,
    _error: Closure<dyn FnMut(ErrorEvent)>,
}

struct PendingPlan {
    revision: u64,
    sent: Instant,
    start: Option<f64>,
    replies: Vec<Option<WorkerReply>>,
}

/// At most one sharded request is in flight. A pool of independent Wasm
/// planners splits the target cells; any worker failure falls back to serial
/// planning without invalidating the still-admitted revision.
pub struct BrowserEditWorker {
    slots: Vec<WorkerSlot>,
    generated_base_len: usize,
    launched: Instant,
    warmup_start: Option<f64>,
    all_ready: bool,
    pending: Option<PendingPlan>,
    disabled: bool,
}

impl BrowserEditWorker {
    pub fn new(
        url: &str,
        scene: SceneId,
        generated_base_len: usize,
        workers: usize,
        perf: Option<&Perf>,
        on_plan_ready: impl Fn() + 'static,
    ) -> Result<Self, JsValue> {
        let worker_count = workers.clamp(1, MAX_EDIT_WORKERS);
        let options = WorkerOptions::new();
        options.set_type(WorkerType::Module);
        let on_ready: Rc<dyn Fn()> = Rc::new(on_plan_ready);
        let mut slots: Vec<WorkerSlot> = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let worker = match Worker::new_with_options(url, &options) {
                Ok(worker) => worker,
                Err(error) => {
                    for slot in &slots {
                        slot.worker.terminate();
                    }
                    return Err(error);
                }
            };
            let mailbox = Rc::new(RefCell::new(Mailbox::default()));
            let messages = mailbox.clone();
            let notify = on_ready.clone();
            let message = Closure::new(move |event: MessageEvent| {
                let mut inbox = messages.borrow_mut();
                let data = event.data();
                if let Some(status) = data.as_string() {
                    if status == "ready" {
                        inbox.ready = true;
                    } else {
                        inbox.error = Some(status);
                    }
                } else if let Ok(reply) = data.dyn_into::<Array>() {
                    let timings = reply
                        .get(3)
                        .dyn_into::<Float64Array>()
                        .map(|values| values.to_vec())
                        .unwrap_or_default();
                    inbox.reply = reply
                        .get(0)
                        .as_f64()
                        .zip(reply.get(1).dyn_into::<Float64Array>().ok())
                        .zip(reply.get(2).as_f64())
                        .map(|((elapsed, plan), memory)| (elapsed, plan, memory, timings));
                    if inbox.reply.is_none() {
                        inbox.error = Some("malformed edit planner reply".into());
                    } else {
                        drop(inbox);
                        notify();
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
            if let Err(error) = worker.post_message(&JsValue::from_str(scene.label())) {
                for slot in &slots {
                    slot.worker.terminate();
                }
                worker.terminate();
                return Err(error);
            }
            slots.push(WorkerSlot {
                worker,
                mailbox,
                _message: message,
                _error: error,
            });
        }
        Ok(Self {
            slots,
            generated_base_len,
            launched: Instant::now(),
            warmup_start: perf.map(Perf::now),
            all_ready: false,
            pending: None,
            disabled: false,
        })
    }

    pub fn poll(&mut self, stream: &mut ClipmapStream, perf: Option<&Perf>) {
        if self.disabled {
            return;
        }
        let mut received: Vec<Option<WorkerReply>> = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let mut inbox = slot.mailbox.borrow_mut();
            if let Some(error) = inbox.error.take() {
                drop(inbox);
                self.fallback(stream, perf, &error);
                return;
            }
            received.push(inbox.reply.take());
        }
        if !self.all_ready {
            let all_ready = self.slots.iter().all(|slot| slot.mailbox.borrow().ready);
            if !all_ready {
                if self.launched.elapsed() > TIMEOUT {
                    self.fallback(stream, perf, "worker startup timed out");
                }
                return;
            }
            self.all_ready = true;
            if let (Some(perf), Some(start)) = (perf, self.warmup_start.take()) {
                perf.span(
                    "edit-worker-warmup",
                    start,
                    perf.now(),
                    &[("workers", self.slots.len() as f64)],
                );
            }
        }
        stream.set_external_edit_planning(true);
        let Some(pending) = self.pending.as_mut() else {
            if received.iter().any(Option::is_some) {
                self.fallback(stream, perf, "unexpected edit worker reply");
            }
            return;
        };
        let shards = pending.replies.len();
        let mut failure: Option<&'static str> = None;
        for (index, reply) in received.into_iter().enumerate() {
            let Some(reply) = reply else { continue };
            if index >= shards {
                failure = Some("unexpected edit worker reply");
                break;
            }
            if pending.replies[index].replace(reply).is_some() {
                failure = Some("duplicate edit worker reply");
                break;
            }
        }
        let done = pending.replies.iter().all(Option::is_some);
        if failure.is_none() && !done && pending.sent.elapsed() > TIMEOUT {
            failure = Some("worker planning timed out");
        }
        if let Some(reason) = failure {
            self.fallback(stream, perf, reason);
            return;
        }
        if !done {
            return;
        }
        let pending = self.pending.take().expect("pending edit plan");
        if let Err(reason) = self.finish_plan(pending, stream, perf) {
            self.fallback(stream, perf, &reason);
        }
    }

    fn finish_plan(
        &mut self,
        pending: PendingPlan,
        stream: &mut ClipmapStream,
        perf: Option<&Perf>,
    ) -> Result<(), String> {
        let PendingPlan {
            revision,
            sent: _,
            start,
            replies,
        } = pending;
        let shards = replies.len();
        let mut bricks = Vec::new();
        let mut reports = Vec::with_capacity(shards);
        let mut total = 0;
        for (shard, reply) in replies.into_iter().enumerate() {
            let reply = reply.ok_or_else(|| "missing edit worker reply".to_string())?;
            let (worker_ms, values, memory_bytes, timings) = reply;
            let bytes = u64::from(values.byte_length());
            let (returned, shard_bricks) =
                decode_response(&values.to_vec()).map_err(|error| error.to_string())?;
            if returned != revision {
                return Err(format!(
                    "edit worker revision mismatch: expected {revision}, got {returned}"
                ));
            }
            let count = shard_bricks.len();
            total += count;
            reports.push((shard, worker_ms, bytes, memory_bytes, timings, count));
            bricks.extend(shard_bricks);
        }
        if !stream.complete_edit_plan(revision, bricks) {
            return Err("worker returned an invalid plan".into());
        }
        if let (Some(perf), Some(start)) = (perf, start) {
            let now = perf.now();
            for (shard, worker_ms, bytes, memory_bytes, timings, count) in reports {
                perf.span(
                    "edit-worker-plan",
                    start,
                    now,
                    &[
                        ("revision", revision as f64),
                        ("workerMs", worker_ms),
                        ("shard", shard as f64),
                        ("shards", shards as f64),
                        ("replyBytes", bytes as f64),
                        ("workerMemoryBytes", memory_bytes),
                        ("bricks", count as f64),
                        ("totalBricks", total as f64),
                        ("decodeMs", timings.first().copied().unwrap_or(0.0)),
                        ("planMs", timings.get(1).copied().unwrap_or(0.0)),
                        ("plannerMs", timings.get(2).copied().unwrap_or(0.0)),
                        ("occupancyMs", timings.get(3).copied().unwrap_or(0.0)),
                        ("activeMs", timings.get(4).copied().unwrap_or(0.0)),
                        ("boundsMs", timings.get(5).copied().unwrap_or(0.0)),
                        ("threads", timings.get(6).copied().unwrap_or(0.0)),
                        ("activeRefs", timings.get(7).copied().unwrap_or(0.0)),
                        ("maxActive", timings.get(8).copied().unwrap_or(0.0)),
                    ],
                );
            }
        }
        Ok(())
    }

    pub fn submit(&mut self, stream: &mut ClipmapStream, perf: Option<&Perf>) {
        if self.disabled || self.pending.is_some() || !self.all_ready {
            return;
        }
        let Some(request) = stream.take_edit_plan_request() else {
            return;
        };
        let started = perf.map(Perf::now);
        let revision = request.revision.number;
        let total_cells: usize = request
            .targets
            .iter()
            .map(|target| target.cells.len())
            .sum();
        let wanted = total_cells.div_ceil(MIN_CELLS_PER_WORKER).max(1);
        let shard_limit = wanted.min(self.slots.len());
        let shard_requests = split_edit_request(request, shard_limit);
        if shard_requests.is_empty() {
            self.fallback(stream, perf, "edit worker request had no target cells");
            return;
        }
        let shards = shard_requests.len();
        let mut request_bytes = 0u64;
        for (index, shard) in shard_requests.into_iter().enumerate() {
            let values = match encode_request(shard, self.generated_base_len) {
                Ok(values) => values,
                Err(reason) => {
                    self.fallback(stream, perf, reason);
                    return;
                }
            };
            let payload = Float64Array::from(values.as_slice());
            let bytes = u64::from(payload.byte_length());
            let transfer = Array::of1(&payload.buffer());
            if let Err(error) = self.slots[index]
                .worker
                .post_message_with_transfer(&payload, &transfer)
            {
                let reason = error.as_string().unwrap_or_else(|| format!("{error:?}"));
                self.fallback(stream, perf, &reason);
                return;
            }
            request_bytes += bytes;
        }
        self.pending = Some(PendingPlan {
            revision,
            sent: Instant::now(),
            start: started,
            replies: (0..shards).map(|_| None).collect(),
        });
        if let (Some(perf), Some(start)) = (perf, started) {
            perf.span(
                "edit-worker-submit",
                start,
                perf.now(),
                &[
                    ("revision", revision as f64),
                    ("requestBytes", request_bytes as f64),
                    ("shards", shards as f64),
                ],
            );
        }
    }

    fn fallback(&mut self, stream: &mut ClipmapStream, perf: Option<&Perf>, reason: &str) {
        log::warn!("edit planner fell back to serial: {reason}");
        if let Some(perf) = perf {
            let end = perf.now();
            perf.span("edit-worker-fallback", end, end, &[]);
        }
        stream.set_external_edit_planning(false);
        for slot in &self.slots {
            slot.worker.terminate();
        }
        self.pending = None;
        self.disabled = true;
    }
}

impl Drop for BrowserEditWorker {
    fn drop(&mut self) {
        for slot in &self.slots {
            slot.worker.set_onmessage(None);
            slot.worker.set_onerror(None);
            slot.worker.terminate();
        }
    }
}

/// The worker reconstructs the generated world once and receives only the
/// authored brush suffix (spheres or capsule tubes) and the current
/// transaction's exact dirty cells.
#[wasm_bindgen]
pub struct BrowserPlanner {
    base: EditList,
    planner: EditPlanner,
    /// decode, plan, planner's setup/occupancy/active/bounds/threads, then the
    /// active edit reference total and maximum.
    last_timings: [f64; 9],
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
            last_timings: [0.0; 9],
        })
    }

    pub fn plan(&mut self, values: &[f64]) -> Result<Float64Array, JsValue> {
        let decode_started = Instant::now();
        let request = decode_request(values, &self.base).map_err(JsValue::from_str)?;
        let decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
        let revision = request.revision.number;
        let plan_started = Instant::now();
        let clock = sdf_platform_web::WEB
            .clock()
            .expect("web platform supplies a clock");
        let bricks = self
            .planner
            .plan_timed(request, clock)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        let plan_ms = plan_started.elapsed().as_secs_f64() * 1000.0;
        let phases = self.planner.last_timings();
        let active_refs: usize = bricks
            .iter()
            .filter(|brick| brick.alias_of.is_none())
            .map(|brick| brick.active.len())
            .sum();
        let max_active = bricks
            .iter()
            .filter(|brick| brick.alias_of.is_none())
            .map(|brick| brick.active.len())
            .max()
            .unwrap_or(0);
        self.last_timings = [
            decode_ms,
            plan_ms,
            phases.planner_ms,
            phases.occupancy_ms,
            phases.active_ms,
            phases.bounds_ms,
            phases.threads as f64,
            active_refs as f64,
            max_active as f64,
        ];
        let output = encode_response(revision, bricks);
        Ok(Float64Array::from(output.as_slice()))
    }

    /// Timing breakdown of the last `plan` call, in milliseconds:
    /// decode, plan, planner setup, occupancy, active lists, bounds, threads.
    pub fn last_timings(&self) -> Float64Array {
        Float64Array::from(self.last_timings.as_slice())
    }
}

fn encode_request(request: EditPlanRequest, generated: usize) -> Result<Vec<f64>, &'static str> {
    let revision = request.revision;
    if revision.number > MAX_SAFE_REVISION {
        return Err("revision exceeds wire range");
    }
    let suffix = revision
        .list
        .edits()
        .get(generated..)
        .ok_or("invalid generated scene prefix")?;
    let mut data = vec![
        revision.number as f64,
        generated as f64,
        revision.base_len as f64,
        f64::from(request.alias_duplicates),
        suffix.len() as f64,
    ];
    for edit in suffix {
        data.extend([f64::from(edit.op.kind()), edit.op.blend()]);
        if let Some((center, radius)) = sphere(&edit.node) {
            data.push(0.0);
            data.extend([center.x, center.y, center.z, radius]);
        } else if let Some((radius, segments)) = tube(&edit.node) {
            data.push(1.0);
            data.push(radius);
            data.push(segments.len() as f64);
            for (a, b) in segments {
                data.extend([a.x, a.y, a.z, b.x, b.y, b.z]);
            }
        } else {
            return Err("edit worker supports translated spheres and capsule tubes");
        }
    }
    data.push(match request.known {
        KnownOccupancy::Unknown => 0.0,
        KnownOccupancy::Empty => 1.0,
    });
    data.push(request.targets.len() as f64);
    for target in request.targets {
        let origin = target.domain.origin();
        data.extend([
            target.level as f64,
            origin.x,
            origin.y,
            origin.z,
            target.domain.brick_size(),
            target.cells.len() as f64,
        ]);
        data.extend(target.cells.into_iter().map(f64::from));
        data.push(target.known.len() as f64);
        data.extend(target.known.into_iter().map(f64::from));
    }
    Ok(data)
}

fn sphere(node: &Node) -> Option<(Vec3, f64)> {
    match node {
        Node::Primitive(Primitive::Sphere { radius }) => Some((Vec3::ZERO, *radius)),
        Node::Transform { transform, child }
            if *transform == Transform::from_translation(transform.translation) =>
        {
            match child.as_ref() {
                Node::Primitive(Primitive::Sphere { radius }) => {
                    Some((transform.translation, *radius))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// A capsule chain is the one non-sphere authored shape the worker needs: the
/// sculpt tube. All capsules share the brush radius and their endpoints are
/// already in world coordinates.
fn tube(node: &Node) -> Option<(f64, Vec<(Vec3, Vec3)>)> {
    let capsule = |node: &Node| match node {
        Node::Primitive(Primitive::Capsule { a, b, radius }) => Some((*a, *b, *radius)),
        _ => None,
    };
    match node {
        Node::Primitive(Primitive::Capsule { .. }) => {
            let (a, b, radius) = capsule(node)?;
            Some((radius, vec![(a, b)]))
        }
        Node::Union(children) if !children.is_empty() => {
            let mut radius = None;
            let mut segments = Vec::with_capacity(children.len());
            for child in children {
                let (a, b, r) = capsule(child)?;
                if radius.is_some_and(|known| known != r) {
                    return None;
                }
                radius = Some(r);
                segments.push((a, b));
            }
            radius.map(|radius| (radius, segments))
        }
        _ => None,
    }
}

fn decode_request(values: &[f64], base: &EditList) -> Result<EditPlanRequest, &'static str> {
    let mut values = Words(values);
    let number = values.number()? as u64;
    let generated = values.count()?;
    let base_len = values.count()?;
    let alias_duplicates = values.number()? != 0.0;
    let count = values.count()?;
    if generated != base.len() || !(generated..=generated.saturating_add(count)).contains(&base_len)
    {
        return Err("worker scene prefix differs from the viewer");
    }
    let mut list = base.clone();
    for _ in 0..count {
        let kind = values.count()?;
        let k = values.number()?;
        let op = match kind {
            0 => EditOp::Union,
            1 => EditOp::Subtract,
            3 => EditOp::SmoothUnion { k },
            4 => EditOp::SmoothSubtract { k },
            _ => return Err("unsupported brush operator"),
        };
        let node = match values.count()? {
            0 => {
                let center = values.vec3()?;
                let radius = values.number()?;
                Node::translate(center, Node::sphere(radius))
            }
            1 => {
                let radius = values.number()?;
                let count = values.count()?;
                let mut segments = Vec::with_capacity(count);
                for _ in 0..count {
                    segments.push((values.vec3()?, values.vec3()?));
                }
                if count == 1 {
                    let (a, b) = segments[0];
                    Node::capsule(a, b, radius)
                } else {
                    Node::union(
                        segments
                            .into_iter()
                            .map(|(a, b)| Node::capsule(a, b, radius)),
                    )
                }
            }
            _ => return Err("unsupported edited shape"),
        };
        list.push(op, node);
    }
    let known = match values.number()? as u32 {
        0 => KnownOccupancy::Unknown,
        1 => KnownOccupancy::Empty,
        _ => return Err("invalid known occupancy"),
    };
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
            let known_cells = values.ids()?;
            if known_cells
                .iter()
                .any(|&cell| cell as usize >= domain.capacity())
            {
                return Err("invalid known cell");
            }
            Ok(EditPlanTarget {
                level,
                domain,
                cells,
                known: known_cells,
            })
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
        known,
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
