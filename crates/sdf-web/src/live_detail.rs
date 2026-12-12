//! Opportunistic detail discovery after ordinary brush revisions publish.

use std::{cell::RefCell, collections::VecDeque, rc::Rc};

use sdf_core::{Aabb, revision::RevisionRef};
use sdf_gpu::{ClipmapRenderer, DetailGrowthStep};
use wasm_bindgen::JsValue;

use crate::{auto_detail, edit_worker::encode_brush_suffix, perf::Perf, scenes::SceneId};

const MAX_QUEUED_REGIONS: usize = 8;
const MAX_PROMOTIONS: usize = 12;
const MAX_EDIT_SIDE: f64 = 4.0;
const PATCH_MARGIN: f64 = 0.375;
const BAKE_BATCH: usize = 32;

#[derive(Clone, Copy)]
struct Request {
    region: Aabb,
    since: Option<f64>,
}

type Reply = Rc<RefCell<Option<Result<bool, JsValue>>>>;

enum Work {
    Checking {
        request: Request,
        revision: RevisionRef,
        reply: Reply,
        started: Option<f64>,
    },
    Baking(Request),
}

pub struct LiveDetail {
    generated: usize,
    queued: VecDeque<Request>,
    work: Option<Work>,
    regions: Vec<Aabb>,
}

impl LiveDetail {
    pub fn new(generated: usize, regions: Vec<Aabb>) -> Self {
        Self {
            generated,
            queued: VecDeque::new(),
            work: None,
            regions,
        }
    }

    pub fn regions(&self) -> &[Aabb] {
        &self.regions
    }

    pub fn needs_background(&self) -> bool {
        match &self.work {
            Some(Work::Checking { reply, .. }) => reply.borrow().is_some(),
            Some(Work::Baking(_)) => true,
            None => !self.queued.is_empty(),
        }
    }

    /// The clipmap remains the source of truth for the immediate edit.
    pub fn observe(&mut self, renderer: &ClipmapRenderer, perf: Option<&Perf>) {
        if self.regions.len() >= MAX_PROMOTIONS {
            return;
        }
        let Some(revision) = renderer.published_revision() else {
            return;
        };
        for bounds in revision
            .changes
            .iter()
            .flat_map(|change| change.old_aabb.into_iter().chain(change.new_aabb))
        {
            if (bounds.max - bounds.min).max_element() <= MAX_EDIT_SIDE
                && !renderer.detail_covers(bounds)
            {
                self.enqueue(Request {
                    region: bounds,
                    since: perf.map(Perf::now),
                });
            }
        }
    }

    fn enqueue(&mut self, request: Request) {
        if let Some(last) = self.queued.back_mut() {
            let union = last.region.union(&request.region);
            if last.region.intersects(&request.region)
                && (union.max - union.min).max_element() <= MAX_EDIT_SIDE
            {
                last.region = union;
                return;
            }
        }
        if self.queued.len() == MAX_QUEUED_REGIONS {
            self.queued.pop_front();
        }
        self.queued.push_back(request);
    }

    /// Run one preparation or bake batch after a canvas submit. Returns true
    /// if GPU commands were submitted and need the existing background fence.
    pub fn step(&mut self, renderer: &mut ClipmapRenderer, perf: Option<&Perf>) -> bool {
        if !renderer.can_grow_detail() {
            return false;
        }
        match self.work.take() {
            Some(Work::Checking {
                request,
                revision,
                reply,
                started,
            }) => {
                let result = reply.borrow_mut().take();
                let Some(result) = result else {
                    self.work = Some(Work::Checking {
                        request,
                        revision,
                        reply,
                        started,
                    });
                    return false;
                };
                if renderer
                    .published_revision()
                    .is_none_or(|current| !std::sync::Arc::ptr_eq(current, &revision))
                {
                    self.enqueue(request);
                    return false;
                }
                let needs_detail = result.unwrap_or_else(|error| {
                    log::warn!("live detail check failed: {error:?}");
                    false
                });
                if let (Some(perf), Some(started)) = (perf, started) {
                    perf.span(
                        "live-detail-check",
                        started,
                        perf.now(),
                        &[
                            ("revision", revision.number as f64),
                            ("selected", f64::from(needs_detail)),
                        ],
                    );
                }
                if needs_detail && !renderer.detail_covers(request.region) {
                    let request_region = request.region.expand(PATCH_MARGIN);
                    match renderer.start_detail_growth(request_region, revision) {
                        Ok(true) => self.work = Some(Work::Baking(request)),
                        Ok(false) => {}
                        Err(error) => log::info!("live detail region skipped: {error}"),
                    }
                }
                false
            }
            Some(Work::Baking(request)) => {
                let started = perf.map(Perf::now);
                match renderer.step_detail_growth(BAKE_BATCH) {
                    Ok(DetailGrowthStep::Waiting) => {
                        self.work = Some(Work::Baking(request));
                        false
                    }
                    Ok(DetailGrowthStep::Stale) => {
                        self.enqueue(request);
                        false
                    }
                    Ok(DetailGrowthStep::Baked(bricks)) => {
                        self.work = Some(Work::Baking(request));
                        if let (Some(perf), Some(started)) = (perf, started) {
                            perf.span(
                                "live-detail-bake",
                                started,
                                perf.now(),
                                &[("bricks", bricks as f64)],
                            );
                        }
                        true
                    }
                    Ok(DetailGrowthStep::Published(bricks)) => {
                        self.regions.push(request.region.expand(PATCH_MARGIN));
                        if let (Some(perf), Some(since)) = (perf, request.since) {
                            perf.span(
                                "live-detail-publish",
                                since,
                                perf.now(),
                                &[
                                    ("revision", renderer.revision_number() as f64),
                                    ("bricks", bricks as f64),
                                    ("regions", self.regions.len() as f64),
                                ],
                            );
                        }
                        true
                    }
                    Err(error) => {
                        log::warn!("live detail bake failed: {error}");
                        false
                    }
                }
            }
            None => {
                if self.regions.len() >= MAX_PROMOTIONS {
                    self.queued.clear();
                    return false;
                }
                let Some(request) = self.queued.pop_front() else {
                    return false;
                };
                if renderer.detail_covers(request.region) {
                    return false;
                }
                let Some(revision) = renderer.published_revision_ref() else {
                    return false;
                };
                let mut words = Vec::new();
                words.extend(request.region.min.to_array());
                words.extend(request.region.max.to_array());
                if let Err(error) = encode_brush_suffix(&revision.list, self.generated, &mut words)
                {
                    log::warn!("live detail request skipped: {error}");
                    return false;
                }
                let reply: Reply = Rc::new(RefCell::new(None));
                let inbox = reply.clone();
                wasm_bindgen_futures::spawn_local(async move {
                    let result = auto_detail::discover_edit(SceneId::CakeMesh, &words).await;
                    *inbox.borrow_mut() = Some(result);
                });
                self.work = Some(Work::Checking {
                    request,
                    revision,
                    reply,
                    started: perf.map(Perf::now),
                });
                false
            }
        }
    }
}
