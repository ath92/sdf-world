//! Message-based edit planning. The worker owns its Wasm memory and warm
//! planner. The main thread keeps revision admission, atlas slots, and WebGPU.
//!
//! Deformed revisions carry sparse sampled lattices as a compact u32 stream.
//! Workers cache each lattice by content fingerprint and receive only the
//! small recent-map stack for previews that share it.

use std::collections::{HashMap, HashSet};
use std::{cell::RefCell, rc::Rc, sync::Arc, time::Duration};

use js_sys::{Array, Float64Array, Uint32Array};
use sdf_core::{
    DeformField, EditList, EditOp, Node, Primitive, Vec3,
    brickmap::{BRICK_GRID, BrickmapDomain},
    clipmap_stream::{
        ClipmapStream, PreparedBrick,
        edit_planning::{
            EditPlanRequest, EditPlanTarget, EditPlanner, KnownOccupancy, split_edit_request,
        },
    },
    math::Transform,
    revision::{RevisionRef, SceneRevision},
};
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{ErrorEvent, MessageEvent, Worker, WorkerOptions, WorkerType};
use web_time::Instant;

use crate::{perf::Perf, preview_pacing::edit_offload_min_cells, scenes::SceneId};
use sdf_core::platform::Platform;

const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_SAFE_REVISION: u64 = (1 << 53) - 1;
/// Upper bound on browser edit planners. Each worker owns a Wasm instance.
const MAX_EDIT_WORKERS: usize = 8;
/// Offloaded edits are split into shards of at least this many target cells.
const MIN_CELLS_PER_WORKER: usize = 256;
/// Magic for the u32 deformation payload sent beside each shard request.
const FIELD_WIRE_MAGIC: u32 = 0x5344_4646;
const SHAPE_SPHERE: u32 = 0;
const SHAPE_TUBE: u32 = 1;
const SHAPE_SPHERE_CHAIN: u32 = 2;
const SHAPE_MIRRORED_SPHERE: u32 = 3;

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
    /// Sampled lattices each worker currently has cached, keyed by lattice
    /// fingerprint. Workers replace this set on every request with fields.
    field_lattices: Vec<HashSet<u64>>,
    generated_base_len: usize,
    launched: Instant,
    overdue_since: Option<Instant>,
    warmup_start: Option<f64>,
    all_ready: bool,
    pending: Option<PendingPlan>,
    disabled: bool,
}

impl BrowserEditWorker {
    pub fn new(
        url: &str,
        scene: &str,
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
            if let Err(error) = worker.post_message(&JsValue::from_str(scene)) {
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
            field_lattices: vec![HashSet::new(); worker_count],
            generated_base_len,
            launched: Instant::now(),
            overdue_since: None,
            warmup_start: perf.map(Perf::now),
            all_ready: false,
            pending: None,
            disabled: false,
        })
    }

    /// Replace the generated prefix in already initialized Wasm instances.
    /// No plan from the old prefix may still be in the mailboxes.
    pub fn rebind(&mut self, source: &str, count: usize, perf: Option<&Perf>) -> bool {
        if self.disabled || self.pending.is_some() || !self.all_ready {
            return false;
        }
        let message = JsValue::from_str(source);
        for slot in &self.slots {
            *slot.mailbox.borrow_mut() = Mailbox::default();
            if slot.worker.post_message(&message).is_err() {
                return false;
            }
        }
        self.field_lattices.iter_mut().for_each(HashSet::clear);
        self.generated_base_len = count;
        self.all_ready = false;
        self.launched = Instant::now();
        self.overdue_since = None;
        self.warmup_start = perf.map(Perf::now);
        true
    }

    pub fn poll(&mut self, stream: &mut ClipmapStream, perf: Option<&Perf>, sculpt_edits: usize) {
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
                // A cold WebGPU pipeline can block the main thread past
                // the deadline. Let queued ready messages run before
                // terminating the pool for the rest of the session.
                if self.launched.elapsed() > TIMEOUT
                    && self
                        .overdue_since
                        .get_or_insert_with(Instant::now)
                        .elapsed()
                        > Duration::from_millis(250)
                {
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
        stream.set_edit_offload_min_cells(edit_offload_min_cells(sculpt_edits));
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
        let field_plan = match build_field_plan(&request.revision, self.generated_base_len) {
            Ok(plan) => plan,
            Err(reason) => {
                self.fallback(stream, perf, reason);
                return;
            }
        };
        let referenced_lattices: HashSet<u64> = field_plan.lattice_ids.iter().copied().collect();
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
        let mut field_bytes = 0u64;
        let mut encoded_lattices = HashMap::new();
        for (index, shard) in shard_requests.into_iter().enumerate() {
            let values = match encode_request(shard, self.generated_base_len, &field_plan) {
                Ok(values) => values,
                Err(reason) => {
                    self.fallback(stream, perf, reason);
                    return;
                }
            };
            let known = self.field_lattices[index].clone();
            let field_words = encode_fields(&field_plan, &known, &mut encoded_lattices);
            let payload = Float64Array::from(values.as_slice());
            let field_payload = Uint32Array::from(field_words.as_slice());
            let bytes = u64::from(payload.byte_length());
            let field_payload_bytes = u64::from(field_payload.byte_length());
            let message = Array::of2(&payload, &field_payload);
            let transfer = Array::of2(&payload.buffer(), &field_payload.buffer());
            if let Err(error) = self.slots[index]
                .worker
                .post_message_with_transfer(&message, &transfer)
            {
                let reason = error.as_string().unwrap_or_else(|| format!("{error:?}"));
                self.fallback(stream, perf, &reason);
                return;
            }
            request_bytes += bytes;
            field_bytes += field_payload_bytes;
            if !field_plan.fields.is_empty() {
                self.field_lattices[index] = referenced_lattices.clone();
            }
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
                    ("fieldBytes", field_bytes as f64),
                    ("fields", field_plan.fields.len() as f64),
                    ("lattices", field_plan.lattice_ids.len() as f64),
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
        stream.set_edit_offload_min_cells(0);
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
/// authored brush suffix (spheres, sphere chains or capsule tubes), its sparse
/// deformation fields, and the current transaction's exact dirty cells.
#[wasm_bindgen]
pub struct BrowserPlanner {
    base: EditList,
    /// Sampled deformation lattices cached by fingerprint. Recent warp stacks
    /// are rebuilt per request, so a pointer-move preview only carries a few
    /// floats once its lattice is resident.
    lattices: HashMap<u64, DeformField>,
    planner: EditPlanner,
    /// decode, plan, planner's setup/occupancy/active/bounds/threads, then the
    /// active edit reference total and maximum.
    last_timings: [f64; 9],
}

#[wasm_bindgen]
impl BrowserPlanner {
    #[wasm_bindgen(constructor)]
    pub fn new(scene: &str) -> Result<BrowserPlanner, JsValue> {
        let base = if scene.starts_with('{') {
            sdf_core::model::Model::from_json(scene)?.compile()?
        } else {
            let id = SceneId::from_name(scene).ok_or("unknown worker scene")?;
            crate::scenes::load(id)?.list
        };
        Ok(Self {
            base,
            lattices: HashMap::new(),
            planner: EditPlanner::default(),
            last_timings: [0.0; 9],
        })
    }

    pub fn plan(&mut self, values: &[f64], field_words: &[u32]) -> Result<Float64Array, JsValue> {
        let decode_started = Instant::now();
        let fields = decode_fields(field_words, &mut self.lattices)
            .map_err(|error| JsValue::from_str(&error))?;
        let request = decode_request(values, &self.base, &fields)
            .map_err(|error| JsValue::from_str(&error))?;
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

struct FieldWire {
    lattice_id: u64,
    recent_words: Vec<u32>,
}

/// The distinct deformation fields in one revision plus the per-edit wrapper
/// mapping needed to rebuild the worker's cached base and authored suffix.
struct FieldPlan {
    fields: Vec<FieldWire>,
    lattice_ids: Vec<u64>,
    lattice_sources: Vec<Arc<DeformField>>,
    /// One field id per generated base edit, or empty when none are wrapped.
    base_ids: Vec<u32>,
    /// One field id per authored suffix edit.
    suffix_ids: Vec<u32>,
}

fn split_root_field(node: &Node) -> (&Node, Option<&Arc<DeformField>>) {
    match node {
        Node::Deform { field, child } => (child, Some(field)),
        _ => (node, None),
    }
}

fn intern_field(
    field: &Arc<DeformField>,
    ids: &mut HashMap<usize, u32>,
    fields: &mut Vec<FieldWire>,
    lattice_ids: &mut Vec<u64>,
    lattice_sources: &mut Vec<Arc<DeformField>>,
    lattice_lookup: &mut HashMap<u64, usize>,
) -> u32 {
    let key = Arc::as_ptr(field) as usize;
    if let Some(id) = ids.get(&key) {
        return *id;
    }
    let id = fields.len() as u32 + 1;
    let lattice_id = field.lattice_fingerprint();
    if let std::collections::hash_map::Entry::Vacant(entry) = lattice_lookup.entry(lattice_id) {
        entry.insert(lattice_ids.len());
        lattice_ids.push(lattice_id);
        lattice_sources.push(Arc::clone(field));
    }
    fields.push(FieldWire {
        lattice_id,
        recent_words: field.encode_recent_words(),
    });
    ids.insert(key, id);
    id
}

fn build_field_plan(revision: &RevisionRef, generated: usize) -> Result<FieldPlan, &'static str> {
    let edits = revision.list.edits();
    if generated > edits.len() {
        return Err("invalid generated scene prefix");
    }
    let mut ids = HashMap::new();
    let mut fields = Vec::new();
    let mut lattice_ids = Vec::new();
    let mut lattice_sources = Vec::new();
    let mut lattice_lookup = HashMap::new();
    let mut base_ids = Vec::with_capacity(generated);
    for edit in &edits[..generated] {
        let (_, field) = split_root_field(&edit.node);
        base_ids.push(match field {
            Some(field) => intern_field(
                field,
                &mut ids,
                &mut fields,
                &mut lattice_ids,
                &mut lattice_sources,
                &mut lattice_lookup,
            ),
            None => 0,
        });
    }
    if base_ids.iter().all(|&id| id == 0) {
        base_ids.clear();
    }
    let mut suffix_ids = Vec::with_capacity(edits.len() - generated);
    for edit in &edits[generated..] {
        let (_, field) = split_root_field(&edit.node);
        suffix_ids.push(match field {
            Some(field) => intern_field(
                field,
                &mut ids,
                &mut fields,
                &mut lattice_ids,
                &mut lattice_sources,
                &mut lattice_lookup,
            ),
            None => 0,
        });
    }
    Ok(FieldPlan {
        fields,
        lattice_ids,
        lattice_sources,
        base_ids,
        suffix_ids,
    })
}

fn push_u64_words(out: &mut Vec<u32>, value: u64) {
    out.push(value as u32);
    out.push((value >> 32) as u32);
}

fn encode_fields(
    plan: &FieldPlan,
    known_lattices: &HashSet<u64>,
    encoded_lattices: &mut HashMap<u64, Vec<u32>>,
) -> Vec<u32> {
    let mut out = Vec::new();
    out.push(FIELD_WIRE_MAGIC);
    out.push(plan.fields.len() as u32);
    out.push(plan.lattice_ids.len() as u32);
    for (index, id) in plan.lattice_ids.iter().enumerate() {
        push_u64_words(&mut out, *id);
        let present = !known_lattices.contains(id);
        out.push(u32::from(present));
        if present {
            if !encoded_lattices.contains_key(id) {
                let words = plan.lattice_sources[index].encode_lattice_words();
                encoded_lattices.insert(*id, words);
            }
            let words = encoded_lattices.get(id).expect("encoded lattice");
            out.push(words.len() as u32);
            out.extend_from_slice(words);
        }
    }
    for field in &plan.fields {
        push_u64_words(&mut out, field.lattice_id);
        out.push(field.recent_words.len() as u32);
        out.extend_from_slice(&field.recent_words);
    }
    out
}

fn encode_request(
    request: EditPlanRequest,
    generated: usize,
    fields: &FieldPlan,
) -> Result<Vec<f64>, &'static str> {
    let revision = request.revision;
    if revision.number > MAX_SAFE_REVISION {
        return Err("revision exceeds wire range");
    }
    let suffix = revision
        .list
        .edits()
        .get(generated..)
        .ok_or("invalid generated scene prefix")?;
    if fields.suffix_ids.len() != suffix.len() {
        return Err("deformation field plan disagrees with the revision suffix");
    }
    if !fields.base_ids.is_empty() && fields.base_ids.len() != generated {
        return Err("deformation field plan disagrees with the generated base");
    }
    let mut data = vec![
        revision.number as f64,
        generated as f64,
        revision.base_len as f64,
        f64::from(request.alias_duplicates),
        suffix.len() as f64,
        fields.base_ids.len() as f64,
    ];
    if !fields.base_ids.is_empty() {
        data.extend(fields.base_ids.iter().map(|&id| f64::from(id)));
    }
    for (index, edit) in suffix.iter().enumerate() {
        let (node, _) = split_root_field(&edit.node);
        data.extend([
            f64::from(edit.op.kind()),
            edit.op.blend(),
            f64::from(fields.suffix_ids[index]),
        ]);
        if let Node::Mirror { symmetry, child } = node {
            let (center, radius) = sphere(child).ok_or("edit worker requires a mirrored sphere")?;
            let origin = symmetry.origin();
            data.push(f64::from(SHAPE_MIRRORED_SPHERE));
            data.extend([
                center.x,
                center.y,
                center.z,
                radius,
                f64::from(symmetry.axes()),
                origin.x,
                origin.y,
                origin.z,
            ]);
        } else if let Some((center, radius)) = sphere(node) {
            data.push(f64::from(SHAPE_SPHERE));
            data.extend([center.x, center.y, center.z, radius]);
        } else if let Some((radius, segments)) = tube(node) {
            data.push(f64::from(SHAPE_TUBE));
            data.push(radius);
            data.push(segments.len() as f64);
            for (a, b) in segments {
                data.extend([a.x, a.y, a.z, b.x, b.y, b.z]);
            }
        } else if let Some((radius, centers)) = sphere_chain(node) {
            data.push(f64::from(SHAPE_SPHERE_CHAIN));
            data.push(radius);
            data.push(centers.len() as f64);
            for center in centers {
                data.extend([center.x, center.y, center.z]);
            }
        } else {
            return Err("edit worker supports translated spheres, sphere chains and capsule tubes");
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

fn sphere_chain(node: &Node) -> Option<(f64, Vec<Vec3>)> {
    let Node::Union(children) = node else {
        return None;
    };
    if children.is_empty() {
        return None;
    }
    let mut radius = None;
    let mut centers = Vec::with_capacity(children.len());
    for child in children {
        let (center, r) = sphere(child)?;
        if radius.is_some_and(|known| known != r) {
            return None;
        }
        radius = Some(r);
        centers.push(center);
    }
    radius.map(|radius| (radius, centers))
}

/// A capsule chain is another authored shape the worker needs: the sculpt
/// tube. All capsules share the brush radius and their endpoints are already
/// in world coordinates.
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

struct FieldWords<'a> {
    words: &'a [u32],
}

impl<'a> FieldWords<'a> {
    fn new(words: &'a [u32]) -> Self {
        Self { words }
    }

    fn remaining(&self) -> usize {
        self.words.len()
    }

    fn take(&mut self) -> Result<u32, String> {
        let (value, rest) = self
            .words
            .split_first()
            .ok_or_else(|| "truncated deformation field payload".to_string())?;
        self.words = rest;
        Ok(*value)
    }

    fn u64(&mut self) -> Result<u64, String> {
        let low = self.take()?;
        let high = self.take()?;
        Ok(u64::from(low) | (u64::from(high) << 32))
    }

    fn slice(&mut self, length: usize) -> Result<&'a [u32], String> {
        let (slice, rest) = self
            .words
            .split_at_checked(length)
            .ok_or_else(|| "truncated deformation field blob".to_string())?;
        self.words = rest;
        Ok(slice)
    }
}

fn decode_fields(
    words: &[u32],
    cache: &mut HashMap<u64, DeformField>,
) -> Result<Vec<Arc<DeformField>>, String> {
    let mut words = FieldWords::new(words);
    if words.take()? != FIELD_WIRE_MAGIC {
        return Err("invalid deformation field payload magic".into());
    }
    let field_count = words.take()? as usize;
    let lattice_count = words.take()? as usize;
    if field_count == 0 {
        if lattice_count != 0 || words.remaining() != 0 {
            return Err("deformation field payload disagrees with its field count".into());
        }
        return Ok(Vec::new());
    }
    if lattice_count == 0 {
        return Err("deformation fields have no lattice payload".into());
    }
    let mut next_cache = HashMap::with_capacity(lattice_count);
    for _ in 0..lattice_count {
        let id = words.u64()?;
        let present = words.take()?;
        let field = match present {
            0 => cache
                .get(&id)
                .cloned()
                .ok_or_else(|| "worker is missing a cached deformation lattice".to_string())?,
            1 => {
                let length = words.take()? as usize;
                let blob = words.slice(length)?;
                let field = DeformField::decode_lattice_words(blob)?;
                if field.lattice_fingerprint() != id {
                    return Err("deformation lattice id mismatch".into());
                }
                field
            }
            _ => return Err("invalid deformation lattice presence flag".into()),
        };
        next_cache.insert(id, field);
    }
    let mut fields = Vec::with_capacity(field_count);
    for _ in 0..field_count {
        let lattice_id = words.u64()?;
        let length = words.take()? as usize;
        let recent = words.slice(length)?;
        let base = next_cache
            .get(&lattice_id)
            .ok_or_else(|| "deformation field references an unknown lattice".to_string())?;
        fields.push(Arc::new(base.with_recent_words(recent)?));
    }
    if words.remaining() != 0 {
        return Err("deformation field payload has trailing words".into());
    }
    *cache = next_cache;
    Ok(fields)
}

fn field_arc(fields: &[Arc<DeformField>], id: u32) -> Result<Arc<DeformField>, String> {
    fields
        .get(
            id.checked_sub(1)
                .ok_or_else(|| "invalid deformation field id".to_string())? as usize,
        )
        .cloned()
        .ok_or_else(|| "invalid deformation field id".to_string())
}

fn wrap_field(node: Node, field_id: u32, fields: &[Arc<DeformField>]) -> Result<Node, String> {
    if field_id == 0 {
        return Ok(node);
    }
    Ok(Node::Deform {
        field: field_arc(fields, field_id)?,
        child: Box::new(node),
    })
}

fn decode_request(
    values: &[f64],
    base: &EditList,
    fields: &[Arc<DeformField>],
) -> Result<EditPlanRequest, String> {
    let mut values = Words(values);
    let number = values.number()? as u64;
    let generated = values.count()?;
    let base_len = values.count()?;
    let alias_duplicates = values.number()? != 0.0;
    let count = values.count()?;
    let base_field_count = values.count()?;
    if generated != base.len() || !(generated..=generated.saturating_add(count)).contains(&base_len)
    {
        return Err("worker scene prefix differs from the viewer".into());
    }
    let mut list = base.clone();
    if base_field_count > 0 {
        if base_field_count != generated {
            return Err("worker base field mapping has the wrong length".into());
        }
        let mut base_field_ids = Vec::with_capacity(base_field_count);
        for _ in 0..base_field_count {
            base_field_ids.push(
                u32::try_from(values.count()?)
                    .map_err(|_| "invalid deformation field id".to_string())?,
            );
        }
        for (index, field_id) in base_field_ids.into_iter().enumerate() {
            if field_id == 0 {
                continue;
            }
            let child = list.edits()[index].node.clone();
            let wrapped = wrap_field(child, field_id, fields)?;
            list.replace_node(index, wrapped);
        }
    }
    for _ in 0..count {
        let kind = values.count()?;
        let k = values.number()?;
        let field_id = u32::try_from(values.count()?)
            .map_err(|_| "invalid deformation field id".to_string())?;
        let op = match kind {
            0 => EditOp::Union,
            1 => EditOp::Subtract,
            3 => EditOp::SmoothUnion { k },
            4 => EditOp::SmoothSubtract { k },
            _ => return Err("unsupported brush operator".into()),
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
            shape if shape == SHAPE_MIRRORED_SPHERE as usize => {
                let center = values.vec3()?;
                let radius = values.number()?;
                let axes = u8::try_from(values.count()?).map_err(|_| "invalid symmetry axes")?;
                let origin = values.vec3()?;
                let symmetry = sdf_core::Symmetry::new(axes, origin).ok_or("invalid symmetry")?;
                Node::mirror(symmetry, Node::translate(center, Node::sphere(radius)))
            }
            shape if shape == SHAPE_SPHERE_CHAIN as usize => {
                let radius = values.number()?;
                let count = values.count()?;
                if count == 0 {
                    return Err("empty sphere chain".into());
                }
                let mut centers = Vec::with_capacity(count);
                for _ in 0..count {
                    centers.push(values.vec3()?);
                }
                let spheres: Vec<Node> = centers
                    .into_iter()
                    .map(|center| Node::translate(center, Node::sphere(radius)))
                    .collect();
                if spheres.len() == 1 {
                    spheres.into_iter().next().expect("checked count")
                } else {
                    Node::union(spheres)
                }
            }
            _ => return Err("unsupported edited shape".into()),
        };
        let node = wrap_field(node, field_id, fields)?;
        list.push(op, node);
    }
    let known = match values.number()? as u32 {
        0 => KnownOccupancy::Unknown,
        1 => KnownOccupancy::Empty,
        _ => return Err("invalid known occupancy".into()),
    };
    let count = values.count()?;
    let targets = (0..count)
        .map(|_| {
            let level = values.count()?;
            let origin = values.vec3()?;
            let brick_size = values.number()?;
            let domain = BrickmapDomain::new(origin, BRICK_GRID, brick_size)
                .map_err(|_| "invalid domain".to_string())?;
            let cells = values.ids()?;
            if cells.iter().any(|&cell| cell as usize >= domain.capacity()) {
                return Err("invalid dirty cell".to_string());
            }
            let known_cells = values.ids()?;
            if known_cells
                .iter()
                .any(|&cell| cell as usize >= domain.capacity())
            {
                return Err("invalid known cell".to_string());
            }
            Ok(EditPlanTarget {
                level,
                domain,
                cells,
                known: known_cells,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    if targets.is_empty() || !values.0.is_empty() {
        return Err("invalid worker request".into());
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
