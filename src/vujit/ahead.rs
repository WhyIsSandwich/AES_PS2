//! VU1 on its own thread, run ahead of the machine.
//!
//! When a VU1 program starts, the whole unit (registers, pipeline, both
//! memories) moves to a worker thread, which runs the program in budget-sized
//! steps and publishes how far it got. The machine keeps a stand-in unit that
//! reads as running. At each service point the machine takes the GIF packets
//! whose XGKICK pair began issuing before that point (the packets a budget run
//! to that point would have queued), and it takes the unit back at the first
//! service point past the start of the pair that ended the program (where a
//! budget run stops it). It only waits when the worker has not got that far.
//!
//! Data the VIF unpacks into VU1 memory while a program runs goes to the
//! worker stamped with its service point. A step never crosses the stamp of a
//! write the worker holds. A write for a point the worker has already passed is
//! exact when the program has neither read nor written that quadword since
//! (the worker keeps the clock of every access): games unpack into the other
//! half of a double buffer. Otherwise the program raced the VIF (it polls data
//! still arriving): the write lands now, and VU1 goes back to running on the
//! machine's thread until the next state load.
//!
//! Reads of VU1 memory or registers from the EE, VU0 or DMA take the unit back
//! at once and see the end of the program.
use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};

/// Cycles per published step. Each step is one budget run.
const STEP: u64 = 1024;
/// The worker waits once it is this far ahead of the machine's clock: a
/// program polling for data must not get far ahead of its arrival.
const LEAD: u64 = 8192;

const EMPTY: u32 = 0;
const POSTED: u32 = 1;
const RUNNING: u32 = 2;
const DONE: u32 = 3;

struct Job {
    vu: Vu,
    /// The access clocks, while the unit is with the machine.
    touch: Option<Box<aruanps2_vu::Touch>>,
    generation: u64,
    invalidate: bool,
    stop: VuStop,
}

/// Words the VIF unpacked at one service point: per quadword its index,
/// the words written (bit k = word k) and their values.
struct Batch {
    stamp: u64,
    qws: Vec<(u16, u8, [u32; 4])>,
}

/// GIF packets queued by the worker: per XGKICK the start clock of its pair
/// and its first quadword in `qw`.
#[derive(Default)]
struct Kicks {
    marks: Vec<(u64, usize)>,
    qw: Vec<[u32; 4]>,
    /// Quadwords before this one were delivered.
    head: usize,
}

struct Shared {
    state: AtomicU32,
    /// Every pair that starts issuing below this clock has issued.
    progress: AtomicU64,
    /// The machine's clock at its last service point.
    now: AtomicU64,
    quit: AtomicBool,
    parked: AtomicBool,
    queued: AtomicUsize,
    slot: Mutex<Option<Box<Job>>>,
    kicks: Mutex<Kicks>,
    batches: Mutex<Vec<Batch>>,
    pending: AtomicUsize,
    /// A program read VIF data that arrived after it had run past it.
    raced: AtomicBool,
}

pub struct Ahead {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
    spare: Option<Box<Job>>,
    /// The finished job, kept until the machine reaches its end.
    done: Option<Box<Job>>,
    /// The unit is on the worker.
    pub(crate) out: bool,
    /// A program raced the VIF: VU1 runs locally until the next state load.
    pub(crate) disabled: bool,
    /// Programs handed to the thread.
    pub(crate) programs: u64,
    invalidate: bool,
    /// Taken back early (a read of VU1 state): the start of the ending pair
    /// and the stop reason, raised once the machine gets there.
    tail: Option<(u64, VuStop)>,
}

impl Ahead {
    pub(crate) fn open() -> Option<Self> {
        let shared = Arc::new(Shared {
            state: AtomicU32::new(EMPTY),
            progress: AtomicU64::new(0),
            now: AtomicU64::new(0),
            quit: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            queued: AtomicUsize::new(0),
            slot: Mutex::new(None),
            kicks: Mutex::new(Kicks::default()),
            batches: Mutex::new(Vec::new()),
            pending: AtomicUsize::new(0),
            raced: AtomicBool::new(false),
        });
        let worker = shared.clone();
        let thread = std::thread::Builder::new()
            .name("AruanPS2 VU1".into())
            .spawn(move || run(&worker))
            .ok()?;
        let spare = Box::new(Job { vu: Vu::new(1), touch: None, generation: 0, invalidate: true, stop: VuStop::Idle });
        Some(Self { shared, thread: Some(thread), spare: Some(spare), done: None, out: false, disabled: false, programs: 0, invalidate: true, tail: None })
    }

    pub fn invalidate_links(&mut self) {
        self.invalidate = true;
    }

    /// After draining, only the compiled blocks can survive a rewind.
    /// Access stamps from a future field would classify the next VIF
    /// write as late, even if the new program never touched that word.
    pub(crate) fn rewind(&mut self, now: u64) {
        debug_assert!(!self.out && self.done.is_none() && self.tail.is_none());
        debug_assert_eq!(self.shared.state.load(Acquire), EMPTY);
        self.invalidate_links();
        self.shared.now.store(now, Relaxed);
        self.shared.progress.store(now, Relaxed);
        self.shared.raced.store(false, Relaxed);
        self.spare.as_mut().expect("drained VU1 job").touch = None;
        self.disabled = false;
    }

    /// Hands a running `vu` to the worker. `vu` becomes the stand-in: it
    /// reads as running, with the same clock, PC, TOP / ITOP and break
    /// enables; `vif1` records what it unpacks into its data memory.
    pub(crate) fn checkout(&mut self, vu: &mut Vu, generation: u64, vif1: &mut crate::vif::Vif) {
        debug_assert!(!self.out && !self.disabled && vu.running());
        self.programs += 1;
        let mut job = self.spare.take().expect("VU1 spare");
        std::mem::swap(&mut job.vu, vu);
        let real = &job.vu;
        vu.cycle = real.cycle;
        vu.de = real.de;
        vu.te = real.te;
        vu.top = real.top;
        vu.itop = real.itop;
        vu.start(real.tpc);
        job.generation = generation;
        job.invalidate = std::mem::take(&mut self.invalidate);
        vif1.written = [0; 64];
        vif1.track = true;
        let s = &self.shared;
        // force_join lifts the lead bound for one program only. Publish
        // a fresh horizon before handing this job to the worker.
        s.now.store(real.cycle, Relaxed);
        s.progress.store(real.cycle, Relaxed);
        *s.slot.lock().unwrap() = Some(job);
        s.state.store(POSTED, Release);
        if s.parked.load(Acquire) {
            if let Some(t) = &self.thread { t.thread().unpark(); }
        }
        self.out = true;
    }

    /// After the machine's devices ran at `now`: what the VIF unpacked into
    /// the stand-in goes to the worker, stamped `now`.
    pub(crate) fn forward(&mut self, now: u64, vu: &Vu, vif1: &mut crate::vif::Vif) {
        if !self.out || vif1.written.iter().all(|&b| b == 0) { return; }
        let mut qws = Vec::new();
        for (i, bits) in vif1.written.iter_mut().enumerate() {
            while *bits != 0 {
                let nibble = bits.trailing_zeros() as usize / 4;
                let mask = (*bits >> (4 * nibble)) as u8 & 15;
                *bits &= !(15 << (4 * nibble));
                let q = i * 16 + nibble;
                let d = &vu.data[q * 16..q * 16 + 16];
                qws.push((q as u16, mask, std::array::from_fn(|k| u32::from_le_bytes(d[4 * k..4 * k + 4].try_into().unwrap()))));
            }
        }
        let s = &self.shared;
        s.batches.lock().unwrap().push(Batch { stamp: now, qws });
        s.pending.fetch_add(1, Release);
    }

    /// The machine reached `now`: queues the GIF packets due before it and,
    /// when the program has ended by then, takes the unit back and returns
    /// the stop reason.
    pub(crate) fn settle(&mut self, now: u64, vu: &mut Vu, gif: &mut GifUnit, vif1: &mut crate::vif::Vif) -> Option<VuStop> {
        let s = &self.shared;
        s.now.fetch_max(now, Relaxed);
        if self.out && self.done.is_none() {
            loop {
                if s.state.load(Acquire) == DONE {
                    self.done = s.slot.lock().unwrap().take();
                    break;
                }
                if s.progress.load(Acquire) >= now { break; }
                std::hint::spin_loop();
            }
        }
        self.deliver(now, gif);
        if let Some(job) = &self.done && job.vu.pair_start < now {
            return Some(self.join(vu, vif1));
        }
        if !self.out && let Some((start, stop)) = self.tail && start < now {
            self.tail = None;
            return Some(stop);
        }
        None
    }

    /// Takes the unit back now (its state at the end of the program), for a
    /// read of VU1 memory or registers. Packets and the stop are still
    /// delivered at their own times by [`Ahead::settle`].
    pub(crate) fn force_join(&mut self, vu: &mut Vu, vif1: &mut crate::vif::Vif) {
        if !self.out { return; }
        let s = &self.shared;
        // Nothing else arrives meanwhile: the program may run to its end.
        s.now.store(u64::MAX - LEAD, Relaxed);
        while self.done.is_none() {
            if s.state.load(Acquire) == DONE {
                self.done = s.slot.lock().unwrap().take();
            } else {
                std::hint::spin_loop();
            }
        }
        let start = self.done.as_ref().unwrap().vu.pair_start;
        let stop = self.join(vu, vif1);
        self.tail = Some((start, stop));
    }

    /// Everything still pending goes out at once (savestates).
    pub(crate) fn drain(&mut self, vu: &mut Vu, gif: &mut GifUnit, vif1: &mut crate::vif::Vif) -> Option<VuStop> {
        self.force_join(vu, vif1);
        self.deliver(u64::MAX, gif);
        self.tail.take().map(|t| t.1)
    }

    fn join(&mut self, vu: &mut Vu, vif1: &mut crate::vif::Vif) -> VuStop {
        let mut job = self.done.take().expect("finished VU1 job");
        // Writes the worker had not taken when the program ended.
        let s = &self.shared;
        let late = std::mem::take(&mut *s.batches.lock().unwrap());
        s.pending.store(0, Release);
        let touch = job.touch.as_deref().expect("VU1 access clocks");
        for b in &late {
            if apply_late(&mut job.vu.data, touch, b) { s.raced.store(true, Relaxed); }
        }
        // The worker had everything else; the stand-in's memory is scratch.
        vif1.track = false;
        vif1.written = [0; 64];
        std::mem::swap(&mut job.vu, vu);
        let stop = job.stop;
        self.spare = Some(job);
        self.out = false;
        if s.raced.load(Relaxed) && !self.disabled {
            self.disabled = true;
            eprintln!("AruanPS2: a VU1 program read VIF data while it arrived; VU1 runs locally until the next state load");
        }
        s.state.store(EMPTY, Release);
        stop
    }

    fn deliver(&mut self, now: u64, gif: &mut GifUnit) {
        let s = &self.shared;
        if s.queued.load(Acquire) == 0 { return; }
        let mut k = s.kicks.lock().unwrap();
        let n = k.marks.partition_point(|&(start, _)| start < now);
        if n == 0 { return; }
        let end = k.marks.get(n).map_or(k.qw.len(), |m| m.1);
        let head = k.head;
        gif.p1.extend(k.qw[head..end].iter().copied());
        k.head = end;
        k.marks.drain(..n);
        if k.marks.is_empty() {
            k.qw.clear();
            k.head = 0;
        } else if k.head > 1 << 16 && 2 * k.head > k.qw.len() {
            let head = std::mem::take(&mut k.head);
            k.qw.drain(..head);
            for m in &mut k.marks { m.1 -= head; }
        }
        s.queued.store(k.marks.len(), Release);
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        self.shared.quit.store(true, Release);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

/// Applies a write the program may already have run past. True when the
/// program read or wrote one of its quadwords at or after the stamp (it
/// raced the VIF); a quadword the program wrote later keeps its value.
fn apply_late(data: &mut [u8], touch: &aruanps2_vu::Touch, b: &Batch) -> bool {
    let mut raced = false;
    for &(q, mask, v) in &b.qws {
        let q = q as usize;
        raced |= touch.read[q] >= b.stamp || touch.written[q] >= b.stamp;
        if touch.written[q] < b.stamp {
            write_qw(data, q, mask, v);
        }
    }
    raced
}

/// Writes the words of `mask` (bit k = word k) of quadword `q`.
fn write_qw(data: &mut [u8], q: usize, mask: u8, v: [u32; 4]) {
    for (k, w) in v.iter().enumerate() {
        if mask & 1 << k != 0 {
            data[q * 16 + 4 * k..q * 16 + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}

/// New writes: the ones for points the program has not reached wait in
/// `ahead` (in stamp order); the others land now.
fn take_batches(s: &Shared, ahead: &mut VecDeque<Batch>, vu: &mut Vu, at: u64) {
    if s.pending.load(Acquire) == 0 { return; }
    let new = std::mem::take(&mut *s.batches.lock().unwrap());
    s.pending.fetch_sub(new.len(), Release);
    for b in new {
        if b.stamp >= at {
            ahead.push_back(b);
        } else {
            let touch = vu.touch.take().unwrap();
            if apply_late(&mut vu.data, &touch, &b) { s.raced.store(true, Relaxed); }
            vu.touch = Some(touch);
        }
    }
}

fn run(s: &Shared) {
    let mut jit = Cache::touching();
    let mut gif = GifUnit::new();
    gif.p1_marks = Some(Vec::new());
    let mut ahead = VecDeque::new();
    loop {
        let mut spins = 0u32;
        while s.state.load(Acquire) != POSTED {
            if s.quit.load(Acquire) { return; }
            spins += 1;
            if spins < 1 << 16 {
                std::hint::spin_loop();
            } else {
                s.parked.store(true, Release);
                if s.state.load(Acquire) != POSTED && !s.quit.load(Acquire) {
                    std::thread::park_timeout(std::time::Duration::from_millis(1));
                }
                s.parked.store(false, Release);
            }
        }
        let mut job = s.slot.lock().unwrap().take().expect("posted VU1 job");
        s.state.store(RUNNING, Release);
        if job.invalidate { jit.invalidate_links(); }
        job.vu.touch = Some(job.touch.take().unwrap_or_else(aruanps2_vu::Touch::new));
        ahead.clear();
        // Every pair starting below `at` has issued; none at or after it.
        let mut at = job.vu.cycle;
        let stop = loop {
            take_batches(s, &mut ahead, &mut job.vu, at);
            while ahead.front().is_some_and(|b| b.stamp <= at) {
                let b = ahead.pop_front().unwrap();
                for &(q, mask, v) in &b.qws { write_qw(&mut job.vu.data, q as usize, mask, v); }
            }
            if at >= s.now.load(Relaxed).saturating_add(LEAD) {
                if s.quit.load(Acquire) { return; }
                std::hint::spin_loop();
                continue;
            }
            let end = ahead.front().map_or(at + STEP, |b| b.stamp.min(at + STEP));
            let stop = if job.vu.cycle < end {
                let budget = end - job.vu.cycle;
                jit.run_generation(&mut job.vu, &mut crate::bus::Vu1Host { gif: &mut gif }, budget, job.generation)
            } else {
                VuStop::Budget
            };
            publish(s, &mut gif);
            if stop != VuStop::Budget || !job.vu.running() { break stop; }
            at = end;
            s.progress.store(at, Release);
        };
        // Writes held for points the program never reached land after it.
        for b in ahead.drain(..) {
            for &(q, mask, v) in &b.qws { write_qw(&mut job.vu.data, q as usize, mask, v); }
        }
        job.stop = stop;
        job.touch = job.vu.touch.take();
        *s.slot.lock().unwrap() = Some(job);
        s.state.store(DONE, Release);
    }
}

fn publish(s: &Shared, gif: &mut GifUnit) {
    let marks = gif.p1_marks.as_mut().unwrap();
    if marks.is_empty() { return; }
    let mut k = s.kicks.lock().unwrap();
    let base = k.qw.len();
    k.marks.extend(marks.drain(..).map(|(start, at)| (start, base + at)));
    k.qw.extend_from_slice(gif.p1.as_slice());
    gif.p1.clear();
    s.queued.store(k.marks.len(), Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewind_drops_future_access_stamps_and_restores_the_lead_bound() {
        let mut a = Ahead::open().unwrap();
        let mut touch = aruanps2_vu::Touch::new();
        touch.read[2] = 9000;
        touch.written[5] = 9001;
        a.spare.as_mut().unwrap().touch = Some(touch);
        a.disabled = true;
        a.shared.raced.store(true, Relaxed);
        a.shared.now.store(u64::MAX - LEAD, Relaxed);
        a.shared.progress.store(9100, Relaxed);
        a.rewind(40);
        assert!(a.spare.as_ref().unwrap().touch.is_none());
        assert_eq!(a.shared.now.load(Relaxed), 40);
        assert_eq!(a.shared.progress.load(Relaxed), 40);
        assert!(!a.disabled && !a.shared.raced.load(Relaxed) && a.invalidate);
    }
}
