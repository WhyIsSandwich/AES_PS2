//! Synchronous guest debugging. Stops return control to the caller for inspection.
//! Timing changes under single stepping. Use a separate run for performance scores.
//!
//! ```
//! use aruanps2::{Ps2, debug::{Access, Stop}};
//! use aruanps2_ee::EeBus;
//!
//! let mut ps2 = Ps2::new();
//! ps2.bus.write32(0x100000, 0xac82_0000); // SW v0, 0(a0)
//! ps2.ee.jump(0x8010_0000);
//! ps2.ee.gpr[4] = 0x8000_4000;
//! ps2.ee.gpr[2] = 42;
//! let mut session = ps2.debug();
//! session.breakpoint(0x8010_0000);
//! session.watch(0x4000..0x4004, Access::Change).unwrap();
//! assert_eq!(session.run(100), Stop::Ee(0x8010_0000));
//! assert_eq!(session.machine().ee.gpr[2], 42);
//! assert_eq!(session.run(100), Stop::Memory);
//! assert_eq!(session.hits()[0].after, 42u32.to_le_bytes());
//! ```
//!
//! Use [Session::machine] at a stop to read the EE registers and physical RAM.
//! Simultaneous memory hits remain available on a PC or VU stop until the
//! next run or step. Scope the session to restore the previous worker policy.
//! A session cannot rewind VU1 work that was already running ahead. Start
//! debugging before launching a program whose first pairs must be observed.
use super::Ps2;
use crate::bus::{EeRam, RAM_SIZE};
use aruanps2_vu::{Vu, VuHost, VuStop};
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    Change,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Ee,
    Dma {
        channel: usize,
        madr: u32,
    },
    Cache,
    /// A change outside ordinary bus writes, e.g. an HLE bulk copy.
    Bulk,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    pub source: Source,
    pub access: Access,
    /// Physical EE RAM offset and complete access width in bytes.
    pub address: u32,
    pub width: usize,
    /// Watched portion of the access.
    pub overlap: Range<u32>,
    pub before: Vec<u8>,
    pub after: Vec<u8>,
    /// EE context at the start of this step, including for device writes.
    pub pc: u32,
    pub cycle: u64,
    pub field: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// Before attempting the instruction at this virtual address.
    Ee(u32),
    /// Before issuing this pair. PC is in microinstruction pairs.
    Vu {
        unit: u8,
        pc: u32,
    },
    /// After the triggering step and device service. Inspect all hits with hits().
    Memory,
    Step,
    Limit,
    Condition,
}

#[derive(Default)]
pub(crate) struct Hooks {
    watches: Vec<(Range<u32>, Access)>,
    hits: Vec<Hit>,
    context: (u32, u64, u64),
    vu: Vec<(u8, u32)>,
    stopped: Option<Stop>,
    pub(super) stalled: bool,
    skip: Option<Stop>,
}

impl Hooks {
    fn record(&mut self, source: Source, addr: usize, before: &[u8], after: Option<&[u8]>) {
        let (pc, cycle, field) = self.context;
        for (range, access) in &self.watches {
            if (*access == Access::Read) != after.is_none() {
                continue;
            }
            let start = addr.max(range.start as usize);
            let end = (addr + before.len()).min(range.end as usize);
            if start >= end {
                continue;
            }
            let slice = start - addr..end - addr;
            let old = &before[slice.clone()];
            let new = &after.unwrap_or(before)[slice];
            if *access == Access::Change && old == new {
                continue;
            }
            self.hits.push(Hit {
                source,
                access: *access,
                address: addr as u32,
                width: before.len(),
                overlap: start as u32..end as u32,
                before: old.to_vec(),
                after: new.to_vec(),
                pc,
                cycle,
                field,
            });
        }
    }

    /// Stop before a matching pair, even when a stalled EE granted a long budget.
    pub(crate) fn run(&mut self, vu: &mut Vu, budget: u64, host: &mut impl VuHost) -> VuStop {
        let end = vu.cycle.saturating_add(budget);
        while vu.running() && vu.cycle < end {
            let point = Stop::Vu {
                unit: vu.unit,
                pc: vu.tpc,
            };
            if self.stopped.is_some() {
                break;
            }
            if self.skip == Some(point) {
                self.skip = None;
            } else if self.vu.contains(&(vu.unit, vu.tpc)) {
                self.stopped = Some(point);
                break;
            }
            let stop = vu.run(1, host);
            if stop != VuStop::Budget {
                return stop;
            }
        }
        VuStop::Budget
    }
}

impl EeRam {
    pub(crate) fn note_read(&mut self, off: usize, len: usize) {
        if self.debug.is_some() {
            let (data, h) = self.debug_parts();
            h.record(Source::Ee, off, &data[off..off + len], None);
        }
    }
    pub(crate) fn note_write(&mut self, off: usize, bytes: &[u8], source: Source) {
        if self.debug.is_some() {
            let (data, h) = self.debug_parts();
            h.record(source, off, &data[off..off + bytes.len()], Some(bytes));
        }
    }
}

/// Exclusive access keeps the normal dispatch loop from skipping watched PCs.
pub struct Session<'a> {
    machine: &'a mut Ps2,
    pcs: Vec<u32>,
    resume: Option<u32>,
    #[cfg(target_arch = "x86_64")]
    restore: (bool, bool),
}

impl Ps2 {
    /// Drain ahead work and use interpreter dispatch until the session is dropped.
    pub fn debug(&mut self) -> Session<'_> {
        #[cfg(target_arch = "x86_64")]
        let restore = (self.bus.vu1_ahead.is_some(), self.vu_iop_overlap);
        self.set_vu1_thread(false);
        #[cfg(target_arch = "x86_64")]
        {
            self.vu_iop_overlap = false;
        }
        self.ensure_gpu();
        self.bus.ram.debug = Some(Box::default());
        Session {
            machine: self,
            pcs: Vec::new(),
            resume: None,
            #[cfg(target_arch = "x86_64")]
            restore,
        }
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        self.machine.bus.ram.debug = None;
        #[cfg(target_arch = "x86_64")]
        {
            self.machine.vu_iop_overlap = self.restore.1;
            if self.restore.0 {
                self.machine.set_vu1_thread(true);
            }
        }
    }
}

impl Session<'_> {
    pub fn machine(&self) -> &Ps2 {
        self.machine
    }
    fn hooks(&mut self) -> &mut Hooks {
        self.machine.bus.ram.debug.as_mut().unwrap()
    }
    /// Match physical and KSEG aliases, as in the EE RAM debugger.
    pub fn breakpoint(&mut self, pc: u32) {
        self.pcs.push(pc & 0x1fff_ffff);
    }
    pub fn vu_breakpoint(&mut self, unit: u8, pc: u32) {
        self.hooks().vu.push((unit, pc));
    }
    /// Half-open physical EE RAM range. Reads are EE data loads, excluding fetches.
    pub fn watch(&mut self, range: Range<u32>, access: Access) -> Result<(), &'static str> {
        if range.is_empty() || range.end as usize > RAM_SIZE {
            return Err("invalid EE RAM range");
        }
        self.hooks().watches.push((range, access));
        Ok(())
    }
    pub fn hits(&self) -> &[Hit] {
        &self.machine.bus.ram.debug.as_ref().unwrap().hits
    }
    pub fn clear(&mut self) {
        self.pcs.clear();
        self.resume = None;
        *self.hooks() = Hooks::default();
    }
    /// One EE issue boundary, including interrupt entry or HLE service.
    pub fn step(&mut self) -> Stop {
        self.drive(1, true, |_| false)
    }
    /// Budget in EE cycles. An instruction may overshoot the deadline.
    pub fn run(&mut self, cycles: u64) -> Stop {
        self.until(cycles, |_| false)
    }
    /// Inspect registers, stack and RAM at EE boundaries without copying a savestate.
    pub fn until(&mut self, cycles: u64, condition: impl FnMut(&Ps2) -> bool) -> Stop {
        self.drive(cycles, false, condition)
    }
    fn drive(&mut self, cycles: u64, step: bool, condition: impl FnMut(&Ps2) -> bool) -> Stop {
        let reason = self.advance(cycles, step, condition);
        self.machine.settle_iop();
        #[cfg(target_arch = "x86_64")]
        self.machine.iop.flush_scheduled();
        reason
    }
    fn advance(
        &mut self,
        cycles: u64,
        step: bool,
        mut condition: impl FnMut(&Ps2) -> bool,
    ) -> Stop {
        self.hooks().hits.clear();
        let m = &mut *self.machine;
        let end = if step {
            u64::MAX
        } else {
            m.ee.cycles.saturating_add(cycles)
        };
        let mut deadline = m.synced;
        let mut shadow: Vec<(usize, Vec<u8>)> = m
            .bus
            .ram
            .debug
            .as_ref()
            .unwrap()
            .watches
            .iter()
            .filter(|(_, access)| *access != Access::Read)
            .map(|(r, _)| (r.start as usize, vec![0; r.len()]))
            .collect();
        while m.ee.cycles < end {
            let now = m.ee.cycles;
            while now >= m.video.next {
                m.video_event();
            }
            let pc = m.ee.pc;
            if !step && self.resume != Some(pc) && self.pcs.contains(&(pc & 0x1fff_ffff)) {
                if m.synced < now {
                    m.retire_devices::<false>(now);
                }
                self.resume = Some(pc);
                return Stop::Ee(pc);
            }
            if condition(m) {
                if m.synced < now {
                    m.retire_devices::<false>(now);
                }
                return Stop::Condition;
            }
            if now >= deadline {
                deadline = m.ee_deadline(now, if step { now + 1 } else { end });
            }
            let (data, h) = m.bus.ram.debug_parts();
            h.context = (pc, now, m.frames);
            h.stalled = false;
            for (off, bytes) in &mut shadow {
                let end = *off + bytes.len();
                bytes.copy_from_slice(&data[*off..end]);
            }
            m.bus.kick = false;
            m.lend_iop_ram();
            m.step_ee(deadline);
            m.lend_iop_ram();
            if !m.bus.ram.debug.as_ref().unwrap().stalled {
                self.resume = None;
            }
            let (data, h) = m.bus.ram.debug_parts();
            for (offset, bytes) in &mut shadow {
                let off = *offset;
                for hit in &h.hits {
                    if hit.access == Access::Read {
                        continue;
                    }
                    let start = off.max(hit.overlap.start as usize);
                    let last = (off + bytes.len()).min(hit.overlap.end as usize);
                    if start < last {
                        let at = start - hit.overlap.start as usize;
                        bytes[start - off..last - off]
                            .copy_from_slice(&hit.after[at..at + last - start]);
                    }
                }
                let after = &data[off..off + bytes.len()];
                if after != bytes.as_slice() {
                    h.record(Source::Bulk, off, bytes, Some(after));
                }
            }
            if step
                || !h.vu.is_empty()
                || m.ee.cycles >= deadline
                || m.bus.kick
                || !h.hits.is_empty()
                || h.stopped.is_some()
            {
                m.retire_devices::<false>(m.ee.cycles);
                deadline = m.ee.cycles;
            }
            let h = m.bus.ram.debug.as_mut().unwrap();
            if let Some(point) = h.stopped.take() {
                h.skip = Some(point);
                return point;
            }
            if !h.hits.is_empty() {
                return Stop::Memory;
            }
            if step && !h.stalled {
                return Stop::Step;
            }
        }
        Stop::Limit
    }
}
