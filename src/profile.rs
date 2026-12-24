//! Host-side profiling built on [`crate::observe`] events.
//!
//! The core publishes scheduler, JIT and device events. This module keeps
//! the counters, the bounded slice trace, the live host-range map used by
//! the sampler, and the report. Nothing here enters savestates.

use std::sync::{Mutex, OnceLock};

use crate::observe::{Activity, ChainExit, Event, Unit, GATE_NAMES};
use crate::sampler::{named_helpers, resolve, SampleBlock, SampleReport, Sampler};

const TRACE_CAP: usize = 4096;

/// Aggregated host measurements for one observed run.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub linked_issues: u64,
    pub standalone_ee_issues: u64,
    pub chain_calls: u64,
    pub chain_exits: [u64; 9],
    pub cold: u64,
    pub windows: u64,
    pub window_fallbacks: u64,
    pub slices: u64,
    pub slices_crossed: u64,
    pub ee_steps: u64,
    pub ee_waits: u64,
    pub iop_idle: u64,
    pub empty_pumps: u64,
    pub invalidations: u64,
    pub compiles: u64,
    pub unloads: u64,
    pub vu_paths: VuPaths,
    pub vu_runs: u64,
    pub vu_commits: u64,
    pub vu_rollbacks: u64,
    pub vu_fallbacks: u64,
    pub worker_starts: u64,
    pub worker_ends: u64,
    pub worker_rollbacks: u64,
    pub replays: u64,
    pub gpu_wait_ns: u64,
    pub gpu_submits: u64,
    pub ipu_calls: u64,
    pub ipu_words: u64,
    pub ipu_ns: u64,
    pub time_ns: [u64; 24],
    pub gates: [u64; GATE_NAMES.len()],
    pub dma_blocked: u64,
    pub samples: SampleReport,
    pub trace: Vec<TraceEvent>,
    pub trace_truncated: bool,
}

/// VU1 non-swift path counts collected from [`Event::VuPaths`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VuPaths {
    pub fmac: u64,
    pub exact: u64,
    pub itof: u64,
    pub division: u64,
    pub flags: u64,
    pub kick: u64,
    pub commits: u64,
}

/// One retained scheduler event for a bounded field trace.
#[derive(Clone, Copy, Debug)]
pub enum TraceEvent {
    Slice {
        start: u64,
        end: u64,
        crossed: bool,
        kick: bool,
    },
    Window {
        pc: u32,
        next: u32,
        done: bool,
        ns: u64,
    },
    Chain {
        pc: u32,
        next: u32,
        issued: u32,
        reason: ChainExit,
    },
    Gates {
        blocked: [bool; GATE_NAMES.len()],
        dma: u32,
    },
}

struct Live {
    unit: Unit,
    pc: Option<u32>,
    host: usize,
    len: usize,
    marks: Vec<(u32, u32)>,
}

struct Inner {
    snap: Snapshot,
    live: Vec<Live>,
    history: Vec<SampleBlock>,
    sampler: Sampler,
}

impl Inner {
    fn new() -> Self {
        Self {
            snap: Snapshot::default(),
            live: Vec::new(),
            history: Vec::new(),
            sampler: Sampler::default(),
        }
    }

    fn remember(&mut self, range: &Live) {
        self.history.push(block_of(range));
    }

    fn record(&mut self, event: Event) {
        match event {
            Event::Code { unit, pc, host, len } => {
                self.snap.compiles += 1;
                self.live.push(Live {
                    unit,
                    pc,
                    host,
                    len,
                    marks: Vec::new(),
                });
            }
            Event::Mark { host, offset, pc } => {
                if let Some(range) = self
                    .live
                    .iter_mut()
                    .rev()
                    .find(|range| host >= range.host && host < range.host.saturating_add(range.len))
                {
                    range.marks.push((offset as u32, pc));
                }
            }
            Event::Unload { host, len } => {
                self.snap.unloads += 1;
                if let Some(i) = self
                    .live
                    .iter()
                    .position(|range| range.host == host && range.len == len)
                {
                    let range = self.live.swap_remove(i);
                    self.remember(&range);
                }
            }
            Event::Chain {
                pc,
                next,
                issued,
                reason,
                ..
            } => {
                self.snap.chain_calls += 1;
                self.snap.linked_issues += u64::from(issued);
                self.snap.chain_exits[reason as usize] += 1;
                self.push_trace(TraceEvent::Chain {
                    pc,
                    next,
                    issued,
                    reason,
                });
            }
            Event::Block {
                unit: Unit::Ee,
                issued,
                ..
            } => self.snap.standalone_ee_issues += u64::from(issued),
            Event::Cold { .. } => self.snap.cold += 1,
            Event::Window {
                pc,
                next,
                done,
                ns,
                ..
            } => {
                self.snap.windows += 1;
                if !done {
                    self.snap.window_fallbacks += 1;
                }
                self.push_trace(TraceEvent::Window { pc, next, done, ns });
            }
            Event::Slice {
                start,
                end,
                crossed,
                kick,
                ..
            } => {
                self.snap.slices += 1;
                self.snap.slices_crossed += u64::from(crossed);
                self.push_trace(TraceEvent::Slice {
                    start,
                    end,
                    crossed,
                    kick,
                });
            }
            Event::EeStep { .. } => self.snap.ee_steps += 1,
            Event::EeWait { start, end } if end > start => self.snap.ee_waits += 1,
            Event::IopIdle { .. } => self.snap.iop_idle += 1,
            Event::EmptyPump { slots } => self.snap.empty_pumps += slots,
            Event::Invalidate { .. } => self.snap.invalidations += 1,
            Event::VuPaths {
                fmac,
                exact,
                itof,
                division,
                flags,
                kick,
                commits,
            } => {
                self.snap.vu_paths.fmac += fmac;
                self.snap.vu_paths.exact += exact;
                self.snap.vu_paths.itof += itof;
                self.snap.vu_paths.division += division;
                self.snap.vu_paths.flags += flags;
                self.snap.vu_paths.kick += kick;
                self.snap.vu_paths.commits += commits;
            }
            Event::VuRun {
                commits,
                rollbacks,
                fallback,
                ..
            } => {
                self.snap.vu_runs += 1;
                self.snap.vu_commits += u64::from(commits);
                self.snap.vu_rollbacks += u64::from(rollbacks);
                self.snap.vu_fallbacks += u64::from(fallback);
            }
            Event::WorkerStart { .. } => self.snap.worker_starts += 1,
            Event::WorkerEnd { .. } => self.snap.worker_ends += 1,
            Event::WorkerRollback { .. } => self.snap.worker_rollbacks += 1,
            Event::Replay { .. } => self.snap.replays += 1,
            Event::GpuWait { ns } => self.snap.gpu_wait_ns += ns,
            Event::GpuSubmit { .. } => self.snap.gpu_submits += 1,
            Event::IpuSample { calls, words, ns } => {
                self.snap.ipu_calls += calls;
                self.snap.ipu_words += words;
                self.snap.ipu_ns += ns;
            }
            Event::Time { activity, ns } => {
                self.snap.time_ns[activity as usize] += ns;
            }
            Event::Gates { blocked, dma } => {
                for (i, hit) in blocked.iter().enumerate() {
                    self.snap.gates[i] += u64::from(*hit);
                }
                self.snap.dma_blocked += u64::from(dma != 0);
                self.push_trace(TraceEvent::Gates { blocked, dma });
            }
            _ => {}
        }
    }

    fn push_trace(&mut self, event: TraceEvent) {
        if self.snap.trace.len() < TRACE_CAP {
            self.snap.trace.push(event);
        } else {
            self.snap.trace_truncated = true;
        }
    }

    fn finish(&mut self) -> Snapshot {
        self.sampler.set_enabled(false);
        let ips = self.sampler.take_ips();
        for range in self.live.drain(..) {
            self.history.push(block_of(&range));
        }
        let mut snap = std::mem::take(&mut self.snap);
        snap.samples = resolve(&ips, &self.history, &named_helpers());
        self.history.clear();
        snap
    }
}

fn block_of(range: &Live) -> SampleBlock {
    SampleBlock {
        unit: unit_name(range.unit),
        start_pc: range.pc.unwrap_or(0),
        host_start: range.host as u64,
        host_len: range.len as u32,
        marks: range.marks.clone(),
    }
}

fn unit_name(unit: Unit) -> &'static str {
    match unit {
        Unit::Ee => "ee",
        Unit::Iop => "iop",
        Unit::Vu0 => "vu0",
        Unit::Vu1 => "vu1",
        Unit::Macro => "macro",
        Unit::Driver => "driver",
    }
}

fn inner() -> &'static Mutex<Inner> {
    static INNER: OnceLock<Mutex<Inner>> = OnceLock::new();
    INNER.get_or_init(|| Mutex::new(Inner::new()))
}

/// Process observer used by [`with_profile`]. Keep this short.
pub fn record(event: Event) {
    if let Ok(mut inner) = inner().lock() {
        inner.record(event);
    }
}

/// Collect observe events for `run`. Call [`crate::observe::install`]
/// with [`record`] once before creating machines if worker-thread
/// `Code` events must be retained for sampling.
pub fn with_profile<R>(sample: bool, run: impl FnOnce() -> R) -> (R, Snapshot) {
    {
        let mut inner = inner().lock().expect("profile lock");
        *inner = Inner::new();
        inner.sampler.set_enabled(sample);
    }
    let result = crate::observe::with_observer(record, run);
    let snap = inner().lock().expect("profile lock").finish();
    (result, snap)
}

impl Snapshot {
    pub fn chain_exit(&self, reason: ChainExit) -> u64 {
        self.chain_exits[reason as usize]
    }

    pub fn time(&self, activity: Activity) -> u64 {
        self.time_ns[activity as usize]
    }

    pub fn line(&self) -> String {
        format!(
            "linked={} standalone={} chains={} windows={} slices={} ee_steps={} gpu_wait_ns={} {}",
            self.linked_issues,
            self.standalone_ee_issues,
            self.chain_calls,
            self.windows,
            self.slices,
            self.ee_steps,
            self.gpu_wait_ns,
            self.samples.line()
        )
    }
}

/// Names for [`Snapshot::chain_exits`].
pub const CHAIN_EXIT_NAMES: [&str; 9] = [
    "guard",
    "budget",
    "code-changed",
    "collision",
    "no-link",
    "page-mapping",
    "protected-store",
    "device",
    "poll",
];

/// Names for [`Snapshot::time_ns`], matching [`Activity`] discriminants.
pub const ACTIVITY_NAMES: [&str; 24] = [
    "ee",
    "interpreter",
    "hle",
    "retire",
    "vu0",
    "vu1",
    "iop",
    "pump",
    "lines",
    "dma",
    "gif",
    "kick",
    "compile-ee",
    "compile-iop",
    "compile-vu",
    "compile-macro",
    "join",
    "submit",
    "present",
    "readback",
    "scanout",
    "queue",
    "barrier",
    "worker-wait",
];
