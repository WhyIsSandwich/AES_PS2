//! SIF, the sub-system interface between the EE and the IOP (register
//! layout as the ps2sdk headers give it).
//!
//! Registers (EE at 0x1000_F200, IOP at 0x1D00_0000, same offsets):
//! MSCOM 0x00 (main -> sub word, written by the EE), SMCOM 0x10 (sub ->
//! main word, written by the IOP), MSFLG 0x20 (EE writes set bits, IOP
//! writes clear them), SMFLG 0x30 (IOP writes set bits, EE writes clear
//! them), CTRL 0x40, BD6 0x60.
//!
//! Data: SIF0 carries IOP -> EE (IOP DMA ch9 pushes, EE DMAC ch5 pops),
//! SIF1 EE -> IOP (EE DMAC ch6 pushes, IOP DMA ch10 pops), both as 32-bit
//! words in FIFOs of [`SIF_FIFO_WORDS`]. SIF2 (EE ch7 / IOP ch2) is a
//! stub: nothing moves through it (open item).

use std::collections::VecDeque;

use aruan_snap::{Reader, Writer};

pub const EE_SIF_BASE: u32 = 0x1000_F200;
pub const IOP_SIF_BASE: u32 = 0x1D00_0000;
pub const SIF_MSCOM: u32 = 0x00;
pub const SIF_SMCOM: u32 = 0x10;
pub const SIF_MSFLG: u32 = 0x20;
pub const SIF_SMFLG: u32 = 0x30;
pub const SIF_CTRL: u32 = 0x40;
pub const SIF_BD6: u32 = 0x60;

/// Assumption: each SIF FIFO holds 32 words (8 quadwords). The manuals
/// available do not give the depth; it only changes how often the two
/// DMA sides alternate.
pub const SIF_FIFO_WORDS: usize = 32;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sif {
    pub mscom: u32,
    pub smcom: u32,
    pub msflg: u32,
    pub smflg: u32,
    /// Assumption: CTRL is one register both sides read; each side's
    /// write stores the value (the bit meanings are not public).
    pub ctrl: u32,
    pub bd6: u32,
    /// IOP -> EE.
    pub fifo0: VecDeque<u32>,
    /// EE -> IOP.
    pub fifo1: VecDeque<u32>,
    /// SBUS interrupt requests waiting to be delivered: to the EE INTC
    /// (line SBUS) and to the IOP INTC.
    pub sbus_to_ee: bool,
    pub sbus_to_iop: bool,
}

impl Sif {
    pub fn new() -> Self {
        Self::default()
    }

    /// EE-side register read (`off` from 0x1000_F200).
    pub fn ee_read(&self, off: u32) -> u32 {
        match off & 0xF0 {
            SIF_MSCOM => self.mscom,
            SIF_SMCOM => self.smcom,
            SIF_MSFLG => self.msflg,
            SIF_SMFLG => self.smflg,
            SIF_CTRL => self.ctrl,
            SIF_BD6 => self.bd6,
            _ => 0,
        }
    }

    pub fn ee_write(&mut self, off: u32, v: u32) {
        match off & 0xF0 {
            SIF_MSCOM => self.mscom = v,
            SIF_MSFLG => self.msflg |= v,
            SIF_SMFLG => self.smflg &= !v,
            SIF_CTRL => self.ctrl = v,
            SIF_BD6 => self.bd6 = v,
            _ => {}
        }
    }

    /// IOP-side register read (`off` from 0x1D00_0000).
    pub fn iop_read(&self, off: u32) -> u32 {
        self.ee_read(off)
    }

    pub fn iop_write(&mut self, off: u32, v: u32) {
        match off & 0xF0 {
            SIF_SMCOM => self.smcom = v,
            SIF_SMFLG => self.smflg |= v,
            SIF_MSFLG => self.msflg &= !v,
            SIF_CTRL => self.ctrl = v,
            SIF_BD6 => self.bd6 = v,
            _ => {}
        }
    }

    /// Room in SIF0 / SIF1 for `words` more words.
    pub fn fifo0_room(&self, words: usize) -> bool {
        self.fifo0.len() + words <= SIF_FIFO_WORDS
    }
    pub fn fifo1_room(&self, words: usize) -> bool {
        self.fifo1.len() + words <= SIF_FIFO_WORDS
    }

    /// A whole quadword from SIF0 for the EE, when one is there.
    pub fn pop0_qword(&mut self) -> Option<[u32; 4]> {
        pop_qword(&mut self.fifo0)
    }
    /// A whole quadword from SIF1 for the IOP, when one is there.
    pub fn pop1_qword(&mut self) -> Option<[u32; 4]> {
        pop_qword(&mut self.fifo1)
    }

    pub fn save(&self, w: &mut Writer) {
        for v in [
            self.mscom, self.smcom, self.msflg, self.smflg, self.ctrl, self.bd6,
        ] {
            w.u32(v);
        }
        w.u32s(&self.fifo0.iter().copied().collect::<Vec<_>>());
        w.u32s(&self.fifo1.iter().copied().collect::<Vec<_>>());
        w.bool(self.sbus_to_ee);
        w.bool(self.sbus_to_iop);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        self.mscom = r.u32()?;
        self.smcom = r.u32()?;
        self.msflg = r.u32()?;
        self.smflg = r.u32()?;
        self.ctrl = r.u32()?;
        self.bd6 = r.u32()?;
        let f0 = r.u32s()?;
        let f1 = r.u32s()?;
        if f0.len() > SIF_FIFO_WORDS || f1.len() > SIF_FIFO_WORDS {
            return Err("sif: bad FIFO length".into());
        }
        self.fifo0 = f0.into();
        self.fifo1 = f1.into();
        self.sbus_to_ee = r.bool()?;
        self.sbus_to_iop = r.bool()?;
        Ok(())
    }
}

fn pop_qword(f: &mut VecDeque<u32>) -> Option<[u32; 4]> {
    if f.len() < 4 {
        return None;
    }
    let mut q = [0u32; 4];
    for x in q.iter_mut() {
        *x = f.pop_front().unwrap();
    }
    Some(q)
}
