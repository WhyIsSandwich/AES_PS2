//! EE interrupt controller (EE User's Manual, INTC chapter): I_STAT and
//! I_MASK at 0x1000_F000 / 0x1000_F010, the interrupt lines of the EE's
//! peripherals, and the INT0 signal to the EE core (Cause.IP2).
//!
//! I_STAT bits are set by a peripheral's interrupt request (an edge) and
//! cleared by writing 1 to them; I_MASK bits are reversed by writing 1 to
//! them. INT0 is asserted while any bit is set in both registers.

use aruan_snap::{Reader, Writer};

pub const I_STAT: u32 = 0x1000_F000;
pub const I_MASK: u32 = 0x1000_F010;

/// Interrupt lines (bit numbers of I_STAT / I_MASK).
pub const INT_GS: u32 = 0;
pub const INT_SBUS: u32 = 1;
pub const INT_VBON: u32 = 2;
pub const INT_VBOF: u32 = 3;
pub const INT_VIF0: u32 = 4;
pub const INT_VIF1: u32 = 5;
pub const INT_VU0: u32 = 6;
pub const INT_VU1: u32 = 7;
pub const INT_IPU: u32 = 8;
pub const INT_TIM0: u32 = 9;
pub const INT_TIM1: u32 = 10;
pub const INT_TIM2: u32 = 11;
pub const INT_TIM3: u32 = 12;
pub const INT_SFIFO: u32 = 13;
pub const INT_VU0WD: u32 = 14;

/// Bits that exist in both registers (15 lines).
pub const LINES_MASK: u32 = 0x7FFF;

/// Names of the lines, for reports.
pub const LINE_NAMES: [&str; 15] = [
    "GS", "SBUS", "VBON", "VBOF", "VIF0", "VIF1", "VU0", "VU1", "IPU", "TIM0", "TIM1", "TIM2",
    "TIM3", "SFIFO", "VU0WD",
];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Intc {
    pub stat: u32,
    pub mask: u32,
    /// Built-in kernel mode (set by `kernel::Kernel::install`, never with
    /// a real BIOS): INT0 follows `events`, the lines raised since the
    /// kernel last took them, and the kernel leaves I_STAT to the game.
    /// Assumption, measured: Silent Hill 2 and Cold Fear clear VBON in
    /// I_STAT and then poll it with interrupts enabled and a VBON handler
    /// installed; with the kernel acknowledging I_STAT before the handlers
    /// they never see the bit and spin forever, with this they run on.
    pub per_event: bool,
    /// Lines raised since the kernel last dispatched them (`per_event`).
    pub events: u32,
}

impl Intc {
    pub fn new() -> Self {
        Self::default()
    }

    /// A peripheral requests an interrupt on `line`.
    pub fn raise(&mut self, line: u32) {
        self.stat |= 1 << line;
        self.events |= 1 << line;
    }

    /// The INT0 level seen by the EE core.
    #[inline]
    pub fn int0(&self) -> bool {
        self.pending() != 0
    }

    /// The masked lines INT0 stands for: I_STAT's, or the new events in
    /// `per_event` mode.
    pub fn pending(&self) -> u32 {
        if self.per_event {
            self.events & self.mask
        } else {
            self.stat & self.mask
        }
    }

    pub fn read(&self, addr: u32) -> u32 {
        match addr & !0xF {
            I_STAT => self.stat,
            I_MASK => self.mask,
            _ => 0,
        }
    }

    /// I_STAT: write 1 to clear; I_MASK: write 1 to reverse.
    pub fn write(&mut self, addr: u32, v: u32) {
        match addr & !0xF {
            I_STAT => self.stat &= !(v & LINES_MASK),
            I_MASK => self.mask ^= v & LINES_MASK,
            _ => {}
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u32(self.stat);
        w.u32(self.mask);
        w.bool(self.per_event);
        w.u32(self.events);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        self.stat = r.u32()? & LINES_MASK;
        self.mask = r.u32()? & LINES_MASK;
        self.per_event = r.bool()?;
        self.events = r.u32()? & LINES_MASK;
        Ok(())
    }
}
