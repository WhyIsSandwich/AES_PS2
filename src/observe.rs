//! Optional scheduler and JIT events for host-side profiling.
//!
//! Count guest instructions issued by linked EE code on this thread.
//! ```
//! use aruanps2::{Ps2, observe::{Event, with_observer}};
//! use std::cell::Cell;
//!
//! thread_local! { static ISSUED: Cell<u64> = const { Cell::new(0) }; }
//! fn count(event: Event) {
//!     if let Event::Chain { issued, .. } = event {
//!         ISSUED.set(ISSUED.get() + u64::from(issued));
//!     }
//! }
//! let mut ps2 = Ps2::new();
//! with_observer(count, || ps2.run_cycles(4096));
//! println!("Linked EE issues: {}", ISSUED.get());
//! ```
use std::cell::Cell;

/// Which compiler owns a published range. VU PCs are microinstruction indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unit {
    Ee,
    Iop,
    Vu0,
    Vu1,
    Macro,
    Driver,
}

/// Reason a native EE chain returned to Rust.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[non_exhaustive]
pub enum ChainExit {
    Guard,
    Budget,
    CodeChanged,
    Collision,
    NoLink,
    PageMapping,
    ProtectedStore,
    Device,
    Poll,
}

/// Guest EE clock values are in cycles. Events can interleave with device work.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Event {
    Video {
        cycle: u64,
        vblank: bool,
    },
    Devices {
        start: u64,
        end: u64,
        overlap: bool,
    },
    VuService {
        unit: u8,
        start: u64,
        end: u64,
    },
    IopService {
        start: u64,
        end: u64,
    },
    GpuWait {
        ns: u64,
    },
    /// Inclusive host time. Nested scopes and worker intervals can overlap.
    Time {
        activity: Activity,
        ns: u64,
    },
    /// The native EE dispatcher may advance even on a fallback.
    Window {
        pc: u32,
        next: u32,
        start: u64,
        end: u64,
        deadline: u64,
        done: bool,
        delay: bool,
        kick: bool,
        ns: u64,
    },
    /// EE execution ended before device catch-up.
    Slice {
        start: u64,
        end: u64,
        next: u32,
        crossed: bool,
        deadline: u64,
        limit: u64,
        video: u64,
        stop_at_vblank: bool,
        kick: bool,
    },
    IopBoundary {
        pc: u32,
        cycle: u64,
    },
    IopPc {
        pc: u32,
        cycle: u64,
    },
    Cop2Wait {
        pc: u32,
    },
    EmptyPump {
        slots: u64,
    },
    /// All active guards, in scheduler evaluation order.
    /// See [GATE_NAMES] for the corresponding names.
    Gates {
        blocked: [bool; GATE_NAMES.len()],
        dma: u32,
    },
    /// VU1 non-swift native work per chain. Exact is a subset of FMAC.
    VuPaths {
        fmac: u64,
        exact: u64,
        itof: u64,
        division: u64,
        flags: u64,
        kick: u64,
        commits: u64,
    },
    /// Samples collected during native execution and delivered on return.
    IpuSample {
        calls: u64,
        words: u64,
        ns: u64,
    },
    Invalidate {
        page: u32,
    },
    /// Entry to an EE execution window, including retries. Native execution
    /// may continue beyond the requested service deadline.
    EeRun {
        pc: u32,
        cycle: u64,
        deadline: u64,
    },
    /// A proven wait ended. Equal clocks mean the EE could not advance.
    EeWait {
        start: u64,
        end: u64,
    },
    /// Full device retirement is about to begin, excluding IOP-only ticks.
    Retire {
        cycle: u64,
    },
    /// New executable range, including any guards, literals and slow paths.
    /// Host addresses are opaque sampling keys. Driver and macro code have no guest PC.
    Code {
        unit: Unit,
        pc: Option<u32>,
        host: usize,
        len: usize,
    },
    /// Remove all mappings starting in this range before reuse.
    Unload {
        host: usize,
        len: usize,
    },
    /// Scalar or VU pair emitter boundary. A fused group is attributed to its first guest PC.
    Mark {
        host: usize,
        offset: usize,
        pc: u32,
    },
    /// One native driver invocation, potentially spanning many linked blocks.
    Chain {
        pc: u32,
        next: u32,
        issued: u32,
        stalls: u32,
        left: u32,
        reason: ChainExit,
    },
    /// Standalone dispatch, outside the linked EE driver.
    Block {
        unit: Unit,
        pc: u32,
        next: u32,
        issued: u32,
    },
    /// A VU cache rebuilt its link table, including after explicit invalidation.
    VuReset {
        unit: u8,
        generation: u64,
    },
    /// One native VU chain. Swift counts include all linked PCs in this call.
    VuRun {
        unit: u8,
        pc: u32,
        next: u32,
        start: u64,
        end: u64,
        commits: u32,
        rollbacks: u32,
        fallback: bool,
    },
    /// A race forced the ahead worker to restart from its checkpoint.
    Replay {
        stamp: u64,
    },
    /// VU1 work handed to the overlap worker.
    WorkerStart {
        cycle: u64,
        deadline: u64,
    },
    /// VU1 work returned to the machine.
    WorkerEnd {
        cycle: u64,
    },
    /// Interpreter step requested by the machine scheduler.
    EeStep {
        pc: u32,
        cycle: u64,
    },
    /// Initial execution horizon, before any instruction changes device state.
    Horizon {
        deadline: u64,
        horizon: u64,
        limit: u64,
        dma_requests: u32,
    },
    /// A collapsed IOP idle loop, in IOP cycles.
    IopIdle {
        pc: u32,
        start: u64,
        end: u64,
    },
    /// Device work submitted to the host renderer.
    GpuSubmit {
        events: usize,
    },
    /// The EE JIT has entered a cold path.
    Cold {
        pc: u32,
    },
    /// VU1 overlap work discarded because the EE returned early.
    WorkerRollback {
        cycle: u64,
    },
}

thread_local! {
    static OBSERVER: Cell<Option<fn(Event)>> = const { Cell::new(None) };
}

/// Observe all machines run synchronously on this thread during `run`.
/// Worker threads do not inherit the callback. Nested scopes replace the
/// outer callback and restore it on return or unwind. Keep callbacks short,
/// non-panicking and avoid re-entering emulation. Their cost affects timings.
pub fn with_observer<R>(callback: fn(Event), run: impl FnOnce() -> R) -> R {
    struct Restore(Option<fn(Event)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OBSERVER.set(self.0);
        }
    }
    let _restore = Restore(OBSERVER.replace(Some(callback)));
    run()
}

static PROCESS: std::sync::OnceLock<fn(Event)> = std::sync::OnceLock::new();

/// Install a process-wide fallback for worker threads and code lifetime events.
/// Install once before creating machines. Returns false if already installed.
/// The listener may run concurrently, including during teardown. Do not block,
/// panic or re-enter the core. A scoped observer takes precedence on its thread.
pub fn install(callback: fn(Event)) -> bool {
    PROCESS.set(callback).is_ok()
}

#[inline]
pub(crate) fn emit(event: Event) {
    if let Some(callback) = OBSERVER
        .try_with(Cell::get)
        .ok()
        .flatten()
        .or_else(|| PROCESS.get().copied())
    {
        callback(event);
    }
}

#[test]
fn unwind_restores_outer_observer() {
    use std::cell::Cell;
    thread_local! { static SEEN: Cell<bool> = const { Cell::new(false) }; }
    with_observer(
        |_| SEEN.set(true),
        || {
            let result = std::panic::catch_unwind(|| with_observer(|_| {}, || panic!("stop")));
            assert!(result.is_err());
            emit(Event::Retire { cycle: 1 });
            assert!(SEEN.get());
        },
    );
}

/// A block owns its publication until its last executable handle goes away.
#[cfg(target_arch = "x86_64")]
pub(crate) struct Range(pub usize, pub usize);
#[cfg(target_arch = "x86_64")]
impl Drop for Range {
    fn drop(&mut self) {
        emit(Event::Unload {
            host: self.0,
            len: self.1,
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Activity {
    Ee,
    Interpreter,
    Hle,
    Retire,
    VU0,
    VU1,
    Iop,
    Pump,
    Lines,
    Dma,
    Gif,
    Kick,
    CompileEe,
    CompileIop,
    CompileVu,
    CompileMacro,
    Join,
    Submit,
    Present,
    Readback,
    Scanout,
    Queue,
    Barrier,
    WorkerWait,
}

pub(crate) struct Timer(pub Activity, pub std::time::Instant);
impl Drop for Timer {
    fn drop(&mut self) {
        emit(Event::Time {
            activity: self.0,
            ns: self.1.elapsed().as_nanos() as u64,
        });
    }
}

thread_local! {
    // Never call user code from a win64 helper. Drain these on return to Rust.
    pub(crate) static KICK_NS: Cell<u64> = const { Cell::new(0) };
    pub(crate) static IPU: Cell<[u64;3]> = const { Cell::new([0;3]) };
    pub(crate) static VU: Cell<[u64;2]> = const { Cell::new([0;2]) };
}

pub(crate) fn flush_kicks() {
    let ns = KICK_NS.take();
    if ns != 0 {
        emit(Event::Time {
            activity: Activity::Kick,
            ns,
        });
    }
}

/// Indices of the scheduler guard array in [Event::Gates].
pub const GATE_NAMES: [&str; 18] = [
    "limit",
    "partial quantum",
    "VU0",
    "visible VU1",
    "DMA",
    "IPU",
    "VIF0",
    "VIF1",
    "GIF queue",
    "GIF mask",
    "VIF0 IRQ",
    "VIF1 IRQ",
    "SIF bus",
    "SIF FIFO",
    "GS IRQ",
    "trace",
    "IOP signalling",
    "pending GS events",
];
