//! VIF0 / VIF1, the VU interface units (EE User's Manual, VIF chapter).
//!
//! A VIF takes a stream of 32-bit words (VIFcodes and their data) from
//! its FIFO, fed by the DMAC (VIF0 ch0, VIF1 ch1) or by 128-bit stores to
//! the FIFO windows (0x1000_4000 / 0x1000_5000), and decodes it into
//! transfers to its VU's memories, VU program starts, and (VIF1) GIF
//! PATH2 data.
//!
//! Commands: NOP, STCYCL, OFFSET, BASE, ITOP, STMOD, MSKPATH3, MARK,
//! FLUSHE, FLUSH, FLUSHA, MSCAL, MSCALF, MSCNT, STMASK, STROW, STCOL, MPG,
//! DIRECT, DIRECTHL and UNPACK in all its vn / vl formats with USN, the
//! write mask, the addition modes and the CL / WL write cycle. Waits
//! (FLUSH*, MSCAL* on a busy VU, MPG on a busy VU, DIRECTHL behind PATH3
//! IMAGE data, DIRECT on a full PATH2 queue) are states the machine
//! re-evaluates after each slice: the VIF never blocks the host thread.
//!
//! Timing assumption: decoding and transfers to VU memory are instant;
//! only the DMAC's rate and the waits above pace a VIF.

use std::collections::VecDeque;

use aruan_snap::{Reader, Writer};
use aruanps2_vu::Vu;

pub const VIF0_REGS: u32 = 0x1000_3800;
pub const VIF1_REGS: u32 = 0x1000_3C00;
pub const VIF0_FIFO: u32 = 0x1000_4000;
pub const VIF1_FIFO: u32 = 0x1000_5000;

// Register offsets.
pub const R_STAT: u32 = 0x00;
pub const R_FBRST: u32 = 0x10;
pub const R_ERR: u32 = 0x20;
pub const R_MARK: u32 = 0x30;
pub const R_CYCLE: u32 = 0x40;
pub const R_MODE: u32 = 0x50;
pub const R_NUM: u32 = 0x60;
pub const R_MASK: u32 = 0x70;
pub const R_CODE: u32 = 0x80;
pub const R_ITOPS: u32 = 0x90;
pub const R_BASE: u32 = 0xA0;
pub const R_OFST: u32 = 0xB0;
pub const R_TOPS: u32 = 0xC0;
pub const R_ITOP: u32 = 0xD0;
pub const R_TOP: u32 = 0xE0;
pub const R_R0: u32 = 0x100;
pub const R_C0: u32 = 0x140;

// STAT bits.
pub const STAT_VPS: u32 = 0x3;
pub const STAT_VEW: u32 = 1 << 2;
pub const STAT_VGW: u32 = 1 << 3;
pub const STAT_MRK: u32 = 1 << 6;
pub const STAT_DBF: u32 = 1 << 7;
pub const STAT_VSS: u32 = 1 << 8;
pub const STAT_VFS: u32 = 1 << 9;
pub const STAT_VIS: u32 = 1 << 10;
pub const STAT_INT: u32 = 1 << 11;
pub const STAT_ER0: u32 = 1 << 12;
pub const STAT_ER1: u32 = 1 << 13;
pub const STAT_FDR: u32 = 1 << 23;

// FBRST bits.
pub const FBRST_RST: u32 = 1 << 0;
pub const FBRST_FBK: u32 = 1 << 1;
pub const FBRST_STP: u32 = 1 << 2;
pub const FBRST_STC: u32 = 1 << 3;

// ERR bits.
pub const ERR_MII: u32 = 1 << 0;
pub const ERR_ME0: u32 = 1 << 1;
pub const ERR_ME1: u32 = 1 << 2;

// Command numbers (bits 30:24 of a VIFcode).
pub const CMD_NOP: u32 = 0x00;
pub const CMD_STCYCL: u32 = 0x01;
pub const CMD_OFFSET: u32 = 0x02;
pub const CMD_BASE: u32 = 0x03;
pub const CMD_ITOP: u32 = 0x04;
pub const CMD_STMOD: u32 = 0x05;
pub const CMD_MSKPATH3: u32 = 0x06;
pub const CMD_MARK: u32 = 0x07;
pub const CMD_FLUSHE: u32 = 0x10;
pub const CMD_FLUSH: u32 = 0x11;
pub const CMD_FLUSHA: u32 = 0x13;
pub const CMD_MSCAL: u32 = 0x14;
pub const CMD_MSCALF: u32 = 0x15;
pub const CMD_MSCNT: u32 = 0x17;
pub const CMD_STMASK: u32 = 0x20;
pub const CMD_STROW: u32 = 0x30;
pub const CMD_STCOL: u32 = 0x31;
pub const CMD_MPG: u32 = 0x4A;
pub const CMD_DIRECT: u32 = 0x50;
pub const CMD_DIRECTHL: u32 = 0x51;

/// Assumption: FIFO depths in quadwords (VIF0 8, VIF1 16). They only
/// change how far the DMAC runs ahead of decoding.
pub const VIF0_FIFO_QW: usize = 8;
pub const VIF1_FIFO_QW: usize = 16;

/// What the rest of the machine lends a VIF for one run.
pub struct VifEnv<'a> {
    pub vu: &'a mut Vu,
    /// GIF PATH2 queue (VIF1 DIRECT / DIRECTHL); `None` for VIF0.
    pub path2: Option<&'a mut VecDeque<[u32; 4]>>,
    /// Quadwords the PATH2 queue may hold.
    pub path2_cap: usize,
    /// PATH1 has data queued or in flight, or PATH2 owns the GIF.
    pub p12_busy: bool,
    /// Any GIF path has data queued or in flight.
    pub gif_busy: bool,
    /// PATH3 is inside an IMAGE-mode tag (DIRECTHL waits).
    pub p3_image: bool,
    /// Out: micro memory was written (MPG): decoded-program caches over
    /// this range are stale.
    pub micro_written: Option<(u32, u32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wait {
    VuIdle,
    /// FLUSH: VU idle and PATH1 / PATH2 done.
    Flush,
    /// FLUSHA: VU idle and the GIF idle.
    FlushA,
    /// MSCALF: as FLUSH, then MSCAL.
    PathsThenStart,
    /// DIRECTHL: PATH3 not inside IMAGE data.
    NoP3Image,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// The next word is a VIFcode.
    Idle,
    /// `self.code` waits for a condition before it runs.
    Wait(Wait),
    StMask,
    StRow(u8),
    StCol(u8),
    Mpg {
        addr: u32,
        left: u32,
    },
    Direct {
        left: u32,
    },
    Unpack,
}

/// An UNPACK in progress.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Up {
    base: u32,
    k: u32,
    n: u32,
    vn: u32,
    vl: u32,
    usn: bool,
    masked: bool,
    cl: u32,
    wl: u32,
    words_left: u32,
    buf: u128,
    nbits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vif {
    pub unit: u8,
    pub fifo: VecDeque<u32>,
    pub stat: u32,
    pub err: u32,
    pub mark: u32,
    pub cycle: u32,
    pub mode: u32,
    pub num: u32,
    pub mask: u32,
    pub code: u32,
    pub itops: u32,
    pub base: u32,
    pub ofst: u32,
    pub tops: u32,
    pub itop: u32,
    pub top: u32,
    pub r: [u32; 4],
    pub c: [u32; 4],
    /// MSKPATH3 state (VIF1).
    pub mskpath3: bool,
    /// Interrupt request for the INTC (taken by the machine).
    pub irq: bool,
    state: State,
    up: Up,
    /// The current VIFcode carries the i bit (and MII does not mask it).
    ibit: bool,
    /// STP: stop at the next VIFcode boundary.
    stop_req: bool,
    /// DIRECT: words of the quadword being gathered.
    dq: [u32; 4],
    dn: u8,
}

impl Vif {
    pub fn new(unit: u8) -> Self {
        Vif {
            unit,
            fifo: VecDeque::new(),
            stat: 0,
            err: 0,
            mark: 0,
            cycle: 0,
            mode: 0,
            num: 0,
            mask: 0,
            code: 0,
            itops: 0,
            base: 0,
            ofst: 0,
            tops: 0,
            itop: 0,
            top: 0,
            r: [0; 4],
            c: [0; 4],
            mskpath3: false,
            irq: false,
            state: State::Idle,
            up: Up::default(),
            ibit: false,
            stop_req: false,
            dq: [0; 4],
            dn: 0,
        }
    }

    /// Assumption: FBRST.RST brings the whole VIF back to its power-on
    /// state (FIFO, command, registers); the manual only says "reset".
    pub fn reset(&mut self) {
        *self = Vif::new(self.unit);
    }

    fn fifo_cap_words(&self) -> usize {
        4 * if self.unit == 0 {
            VIF0_FIFO_QW
        } else {
            VIF1_FIFO_QW
        }
    }

    /// The FIFO has room for a quadword.
    pub fn can_accept(&self) -> bool {
        self.fifo.len() + 4 <= self.fifo_cap_words()
    }

    /// A data quadword from the DMAC or the FIFO window.
    pub fn push(&mut self, q: [u32; 4]) {
        self.fifo.extend(q);
    }

    /// A DMAtag quadword transferred with CHCR.TTE: only its upper 64
    /// bits (two VIFcodes) enter the VIF.
    pub fn push_tag(&mut self, q: [u32; 4]) {
        self.fifo.extend([q[2], q[3]]);
    }

    /// Stopped (STP, ForceBreak, i-bit) or stalled on an unmasked error.
    pub fn stalled(&self) -> bool {
        self.stat & (STAT_VSS | STAT_VFS | STAT_VIS) != 0
            || (self.stat & STAT_ER0 != 0 && self.err & ERR_ME0 == 0)
            || (self.stat & STAT_ER1 != 0 && self.err & ERR_ME1 == 0)
    }

    /// Nothing queued and no command in progress.
    pub fn idle(&self) -> bool {
        self.state == State::Idle && self.fifo.is_empty()
    }

    fn stat_value(&self) -> u32 {
        let vps = match self.state {
            State::Idle => 0,
            State::Wait(_) => 2,
            _ if self.fifo.is_empty() => 1,
            _ => 3,
        };
        let vew = matches!(
            self.state,
            State::Wait(Wait::VuIdle | Wait::Flush | Wait::FlushA | Wait::PathsThenStart)
        );
        let vgw = matches!(
            self.state,
            State::Wait(Wait::Flush | Wait::FlushA | Wait::PathsThenStart | Wait::NoP3Image)
        );
        let fqc = (self.fifo.len() as u32).div_ceil(4).min(31);
        let mut s = self.stat & !(STAT_VPS | STAT_VEW | STAT_VGW) & !(0x1F << 24);
        s |= vps | (vew as u32) << 2 | ((vgw && self.unit == 1) as u32) << 3 | fqc << 24;
        if self.unit == 0 {
            s &= !(STAT_DBF | STAT_FDR);
        }
        s
    }

    /// Register read; `off` from the unit's register base.
    pub fn read(&self, off: u32) -> u32 {
        let v1 = self.unit == 1;
        match off & 0x3F0 {
            R_STAT => self.stat_value(),
            R_ERR => self.err,
            R_MARK => self.mark,
            R_CYCLE => self.cycle,
            R_MODE => self.mode,
            R_NUM => self.num,
            R_MASK => self.mask,
            R_CODE => self.code,
            R_ITOPS => self.itops,
            R_BASE if v1 => self.base,
            R_OFST if v1 => self.ofst,
            R_TOPS if v1 => self.tops,
            R_ITOP => self.itop,
            R_TOP if v1 => self.top,
            o @ 0x100..=0x130 => self.r[((o - R_R0) >> 4) as usize],
            o @ 0x140..=0x170 => self.c[((o - R_C0) >> 4) as usize],
            _ => 0,
        }
    }

    /// Register write. FBRST, ERR, MARK and STAT.FDR are the documented
    /// writable fields. Assumption: CYCLE, MODE, MASK, ITOPS, R0-R3 and
    /// C0-C3 are also writable from the EE (debug / restore use); the
    /// rest is read only.
    pub fn write(&mut self, off: u32, v: u32) {
        match off & 0x3F0 {
            R_STAT if self.unit == 1 => self.stat = (self.stat & !STAT_FDR) | (v & STAT_FDR),
            R_FBRST => {
                if v & FBRST_RST != 0 {
                    self.reset();
                    return;
                }
                if v & FBRST_FBK != 0 {
                    self.stat |= STAT_VFS;
                }
                if v & FBRST_STP != 0 {
                    self.stop_req = true;
                }
                if v & FBRST_STC != 0 {
                    self.stat &= !(STAT_VSS | STAT_VFS | STAT_VIS | STAT_INT | STAT_ER0 | STAT_ER1);
                    self.stop_req = false;
                }
            }
            R_ERR => self.err = v & 7,
            R_MARK => {
                self.mark = v & 0xFFFF;
                self.stat &= !STAT_MRK;
            }
            R_CYCLE => self.cycle = v & 0xFFFF,
            R_MODE => self.mode = v & 3,
            R_MASK => self.mask = v,
            R_ITOPS => self.itops = v & 0x3FF,
            o @ 0x100..=0x130 => self.r[((o - R_R0) >> 4) as usize] = v,
            o @ 0x140..=0x170 => self.c[((o - R_C0) >> 4) as usize] = v,
            _ => {}
        }
    }

    #[inline]
    pub(crate) fn waiting_on_vector(&self) -> bool {
        matches!(self.state, State::Wait(Wait::VuIdle | Wait::Flush | Wait::FlushA | Wait::PathsThenStart))
    }

    #[inline]
    pub(crate) fn no_work(&self) -> bool {
        // An incomplete payload is still busy in STAT, but scheduling
        // it cannot make progress until new data arrives. Wait, DIRECT
        // and UNPACK can have pending work even with an empty FIFO.
        self.fifo.is_empty() && !self.stop_req && matches!(self.state,
            State::Idle | State::StMask | State::StRow(_) | State::StCol(_) | State::Mpg { .. })
    }

    /// Decodes as much of the FIFO as the machine's state allows; true
    /// when anything happened.
    pub fn run(&mut self, env: &mut VifEnv) -> bool {
        let mut progress = false;
        loop {
            if self.stalled() {
                break;
            }
            match self.state {
                State::Idle => {
                    if self.stop_req {
                        self.stop_req = false;
                        self.stat |= STAT_VSS;
                        break;
                    }
                    let Some(code) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    self.code = code;
                    self.ibit = code >> 31 != 0 && self.err & ERR_MII == 0;
                    self.begin(code, env);
                }
                State::Wait(w) => {
                    if !self.wait_over(w, env) {
                        break;
                    }
                    progress = true;
                    self.after_wait(env);
                }
                State::StMask => {
                    let Some(w) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    self.mask = w;
                    self.done();
                }
                State::StRow(i) | State::StCol(i) => {
                    let Some(w) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    if matches!(self.state, State::StRow(_)) {
                        self.r[i as usize] = w;
                        self.state = State::StRow(i + 1);
                    } else {
                        self.c[i as usize] = w;
                        self.state = State::StCol(i + 1);
                    }
                    if i == 3 {
                        self.done();
                    }
                }
                State::Mpg { addr, left } => {
                    let Some(w) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    let len = env.vu.micro.len() as u32;
                    let o = (addr & (len - 1)) as usize;
                    env.vu.micro[o..o + 4].copy_from_slice(&w.to_le_bytes());
                    let (lo, hi) = env.micro_written.unwrap_or((o as u32, o as u32 + 4));
                    env.micro_written = Some((lo.min(o as u32), hi.max(o as u32 + 4)));
                    self.num = (left - 1).div_ceil(2);
                    if left == 1 {
                        self.done();
                    } else {
                        self.state = State::Mpg {
                            addr: addr + 4,
                            left: left - 1,
                        };
                    }
                }
                State::Direct { left } => {
                    let Some(p2) = env.path2.as_deref_mut() else {
                        self.done();
                        continue;
                    };
                    // Whole quadwords move in one go while none is half
                    // assembled; the word path below handles the rest.
                    let room = env.path2_cap.saturating_sub(p2.len());
                    let whole = (left as usize).min(room).min(self.fifo.len() / 4);
                    if self.dn == 0 && whole != 0 {
                        let mut words = self.fifo.drain(..whole * 4);
                        for _ in 0..whole {
                            let mut q = [0u32; 4];
                            for w in &mut q { *w = words.next().unwrap(); }
                            p2.push_back(q);
                        }
                        drop(words);
                        progress = true;
                        let left = left - whole as u32;
                        self.num = left;
                        if left == 0 {
                            self.done();
                        } else {
                            self.state = State::Direct { left };
                        }
                        continue;
                    }
                    if self.dn == 4 {
                        if p2.len() >= env.path2_cap {
                            break;
                        }
                        p2.push_back(self.dq);
                        self.dn = 0;
                        progress = true;
                        self.num = left - 1;
                        if left == 1 {
                            self.done();
                        } else {
                            self.state = State::Direct { left: left - 1 };
                        }
                        continue;
                    }
                    let Some(w) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    self.dq[self.dn as usize] = w;
                    self.dn += 1;
                }
                State::Unpack => {
                    let (p, fin) = self.unpack_step(env.vu);
                    progress |= p;
                    if fin {
                        self.done();
                    } else {
                        break;
                    }
                }
            }
        }
        progress
    }

    /// The command in progress is complete: back to Idle; the i bit
    /// interrupt and stall happen here.
    fn done(&mut self) {
        self.state = State::Idle;
        if self.ibit {
            self.ibit = false;
            self.stat |= STAT_INT | STAT_VIS;
            self.irq = true;
        }
    }

    fn invalid(&mut self) {
        self.stat |= STAT_ER1;
        if self.err & ERR_ME1 == 0 {
            self.irq = true;
        }
        self.done();
    }

    fn begin(&mut self, code: u32, env: &mut VifEnv) {
        let cmd = (code >> 24) & 0x7F;
        let imm = code & 0xFFFF;
        let num = (code >> 16) & 0xFF;
        let v1 = self.unit == 1;
        match cmd {
            CMD_NOP => self.done(),
            CMD_STCYCL => {
                self.cycle = imm;
                self.done();
            }
            CMD_OFFSET => {
                if v1 {
                    self.ofst = imm & 0x3FF;
                    self.stat &= !STAT_DBF;
                    self.tops = self.base;
                }
                self.done();
            }
            CMD_BASE => {
                if v1 {
                    self.base = imm & 0x3FF;
                }
                self.done();
            }
            CMD_ITOP => {
                self.itops = imm & 0x3FF;
                self.done();
            }
            CMD_STMOD => {
                self.mode = imm & 3;
                self.done();
            }
            CMD_MSKPATH3 => {
                if v1 {
                    self.mskpath3 = imm & 0x8000 != 0;
                }
                self.done();
            }
            CMD_MARK => {
                self.mark = imm;
                self.stat |= STAT_MRK;
                self.done();
            }
            CMD_FLUSHE => self.state = State::Wait(Wait::VuIdle),
            // Assumption: on VIF0 FLUSH / FLUSHA wait like FLUSHE (VIF0
            // has no GIF path).
            CMD_FLUSH => self.state = State::Wait(if v1 { Wait::Flush } else { Wait::VuIdle }),
            CMD_FLUSHA => self.state = State::Wait(if v1 { Wait::FlushA } else { Wait::VuIdle }),
            CMD_MSCAL | CMD_MSCNT => self.state = State::Wait(Wait::VuIdle),
            CMD_MSCALF => {
                self.state = State::Wait(if v1 {
                    Wait::PathsThenStart
                } else {
                    Wait::VuIdle
                })
            }
            CMD_STMASK => self.state = State::StMask,
            CMD_STROW => self.state = State::StRow(0),
            CMD_STCOL => self.state = State::StCol(0),
            CMD_MPG => self.state = State::Wait(Wait::VuIdle),
            CMD_DIRECT | CMD_DIRECTHL => {
                if !v1 {
                    // Assumption: DIRECT / DIRECTHL on VIF0 are invalid
                    // commands (VIF0 has no PATH2); no data is consumed.
                    self.invalid();
                    return;
                }
                if cmd == CMD_DIRECTHL {
                    self.state = State::Wait(Wait::NoP3Image);
                } else {
                    self.start_direct();
                }
            }
            0x60..=0x7F => self.start_unpack(cmd, num, imm),
            _ => self.invalid(),
        }
        let _ = env;
    }

    fn start_direct(&mut self) {
        let imm = self.code & 0xFFFF;
        let n = if imm == 0 { 0x1_0000 } else { imm };
        self.num = n;
        self.dn = 0;
        self.state = State::Direct { left: n };
    }

    fn wait_over(&self, w: Wait, env: &VifEnv) -> bool {
        let vu_idle = !env.vu.running();
        let p2_empty = env.path2.as_ref().is_none_or(|q| q.is_empty());
        match w {
            Wait::VuIdle => vu_idle,
            Wait::Flush | Wait::PathsThenStart => vu_idle && !env.p12_busy && p2_empty,
            Wait::FlushA => vu_idle && !env.gif_busy && p2_empty,
            Wait::NoP3Image => !env.p3_image,
        }
    }

    fn after_wait(&mut self, env: &mut VifEnv) {
        let cmd = (self.code >> 24) & 0x7F;
        let imm = self.code & 0xFFFF;
        match cmd {
            CMD_MSCAL | CMD_MSCALF => {
                self.start_vu(env.vu, Some(imm));
                self.done();
            }
            CMD_MSCNT => {
                self.start_vu(env.vu, None);
                self.done();
            }
            CMD_MPG => {
                let n = match (self.code >> 16) & 0xFF {
                    0 => 256,
                    n => n,
                };
                self.num = n;
                self.state = State::Mpg {
                    addr: imm * 8,
                    left: n * 2,
                };
            }
            CMD_DIRECTHL => self.start_direct(),
            _ => self.done(),
        }
    }

    /// MSCAL / MSCALF / MSCNT: TOP / ITOP handed over, the double buffer
    /// flipped (VIF1), the VU started (`None` = continue at its TPC).
    fn start_vu(&mut self, vu: &mut Vu, at: Option<u32>) {
        if self.unit == 1 {
            self.top = self.tops;
            vu.top = self.top as u16;
            self.stat ^= STAT_DBF;
            self.tops = if self.stat & STAT_DBF != 0 {
                self.base + self.ofst
            } else {
                self.base
            } & 0x3FF;
        }
        self.itop = self.itops;
        vu.itop = self.itop as u16;
        let pc = at.unwrap_or(vu.tpc);
        vu.start(pc);
    }

    fn start_unpack(&mut self, cmd: u32, num: u32, imm: u32) {
        let vl = cmd & 3;
        let vn = (cmd >> 2) & 3;
        if vl == 3 && vn != 3 {
            // Assumption: S-5, V2-5 and V3-5 are invalid commands.
            self.invalid();
            return;
        }
        let n = if num == 0 { 256 } else { num };
        let mut addr = imm & 0x3FF;
        if self.unit == 1 && imm & 0x8000 != 0 {
            addr += self.tops;
        }
        let (cl, wl) = cycle_regs(self.cycle);
        let data = data_vectors(n, cl, wl);
        let bits = vector_bits(vn, vl);
        self.up = Up {
            base: addr,
            k: 0,
            n,
            vn,
            vl,
            usn: imm & 0x4000 != 0,
            masked: cmd & 0x10 != 0,
            cl,
            wl,
            words_left: (data * bits).div_ceil(32),
            buf: 0,
            nbits: 0,
        };
        self.num = n;
        self.state = State::Unpack;
    }

    /// Whole word-aligned vectors in normal mode. Only consume words that
    /// are already available, leaving partial vectors to the bit reader.
    /// Track STCYCL skip gaps incrementally instead of dividing per vector.
    #[inline]
    fn unpack_words<const WORDS: usize>(&mut self, vu: &mut Vu) {
        let u = &mut self.up;
        let mask = vu.qw_mask();
        let mut pos = u.k % u.wl;
        let mut addr = u.base + u.k / u.wl * u.cl + pos;
        let mut remaining = (u.n-u.k).min(u.words_left / WORDS as u32) as usize;
        while remaining != 0 {
            let input = self.fifo.as_slices().0;
            let n = remaining.min(input.len() / WORDS);
            if n == 0 { break; }
            let input = &input[..n * WORDS];
            if WORDS == 4 && u.cl == u.wl && n <= (mask + 1 - (addr & mask)) as usize {
                let at = (addr & mask) as usize * 16;
                let dst = &mut vu.data[at..at + n*16];
                #[cfg(target_endian="little")]
                {
                    // SAFETY: this read-only view spans exactly the initialized
                    // bytes of the input words and expires before draining.
                    let bytes = unsafe { std::slice::from_raw_parts(input.as_ptr().cast(), n*16) };
                    dst.copy_from_slice(bytes);
                }
                #[cfg(target_endian="big")]
                for (d,w) in dst.chunks_exact_mut(4).zip(input) { d.copy_from_slice(&w.to_le_bytes()); }
                addr += n as u32;
            } else {
                for src in input.chunks_exact(WORDS) {
                    let x = src[0];
                    let lanes = if WORDS == 4 { [x,src[1],src[2],src[3]] }
                    else if WORDS == 3 { [x,src[1],src[2],0] }
                    else if WORDS == 2 && u.vn == 3 {
                        let y = src[1];
                        let widen = |v:u32| if u.usn {v & 65535} else {v as i16 as i32 as u32};
                        [widen(x),widen(x>>16),widen(y),widen(y>>16)]
                    } else if WORDS == 2 { [x,src[1],0,0] }
                    else if u.vn == 3 {
                        x.to_le_bytes().map(|b| if u.usn {b as u32} else {b as i8 as i32 as u32})
                    } else { [x;4] };
                    let at = (addr & mask) as usize * 16;
                    for (dst,word) in vu.data[at..at+16].chunks_exact_mut(4).zip(lanes) {
                        dst.copy_from_slice(&word.to_le_bytes());
                    }
                    addr += 1;
                    pos += 1;
                    if pos == u.wl { pos = 0; addr += u.cl-u.wl; }
                }
            }
            self.fifo.drain(..n*WORDS);
            remaining -= n;
            u.k += n as u32;
            u.words_left -= (n*WORDS) as u32;
        }
        self.num = u.n-u.k;
    }

    /// Any other format in normal mode without mask or fill: the packed
    /// vectors are read straight from the FIFO's first contiguous run
    /// through the same bit buffer the per-word reader keeps, so a vector
    /// split across calls continues exactly as there.
    fn unpack_packed(&mut self, vu: &mut Vu) {
        let u = self.up;
        let bits = vector_bits(u.vn, u.vl);
        let qmask = vu.qw_mask();
        let input = self.fifo.as_slices().0;
        let (mut buf, mut nbits, mut used) = (u.buf, u.nbits, 0usize);
        let mut words_left = u.words_left;
        let mut k = u.k;
        let mut pos = k % u.wl;
        let mut addr = u.base + k / u.wl * u.cl + pos;
        while k < u.n {
            while nbits < bits && words_left > 0 && used < input.len() {
                buf |= (input[used] as u128) << nbits;
                nbits += 32;
                used += 1;
                words_left -= 1;
            }
            if nbits < bits { break; }
            let v = buf & low_mask(bits);
            buf = buf.checked_shr(bits).unwrap_or(0);
            nbits -= bits;
            let [x, y, z, w] = expand(v, u.vn, u.vl, u.usn);
            let q = x as u128 | (y as u128) << 32 | (z as u128) << 64 | (w as u128) << 96;
            let at = (addr & qmask) as usize * 16;
            vu.data[at..at + 16].copy_from_slice(&q.to_le_bytes());
            k += 1;
            addr += 1;
            pos += 1;
            if pos == u.wl { pos = 0; addr += u.cl - u.wl; }
        }
        self.fifo.drain(..used);
        self.up.buf = buf;
        self.up.nbits = nbits;
        self.up.words_left = words_left;
        self.up.k = k;
        self.num = u.n - k;
    }

    /// Writes as many vectors as the FIFO's data allows; returns
    /// (progress, finished).
    fn unpack_step(&mut self, vu: &mut Vu) -> (bool, bool) {
        let mut progress = false;
        let bits = vector_bits(self.up.vn, self.up.vl);
        let normal = self.mode == 0 && !self.up.masked && self.up.cl >= self.up.wl && self.up.wl != 0;
        let plain = normal && (self.up.vl == 0 || (self.up.vn == 3 && self.up.vl <= 2));
        while self.up.k < self.up.n {
            if plain && self.up.nbits == 0 && self.fifo.len() >= 4 {
                let old = self.up.k;
                match bits {
                    128 => self.unpack_words::<4>(vu),
                    96 => self.unpack_words::<3>(vu),
                    64 => self.unpack_words::<2>(vu),
                    32 => self.unpack_words::<1>(vu),
                    _ => unreachable!(),
                }
                progress |= old != self.up.k;
                if self.up.k == self.up.n { break; }
            }
            if normal && !self.fifo.is_empty() {
                let old = self.up.k;
                self.unpack_packed(vu);
                progress |= old != self.up.k;
                if self.up.k == self.up.n { break; }
            }
            let u = self.up;
            let pos = u.k % u.wl;
            let fill = u.cl < u.wl && pos >= u.cl;
            let raw = if fill {
                None
            } else {
                while self.up.nbits < bits && self.up.words_left > 0 {
                    let Some(w) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    self.up.buf |= (w as u128) << self.up.nbits;
                    self.up.nbits += 32;
                    self.up.words_left -= 1;
                }
                if self.up.nbits < bits {
                    return (progress, false);
                }
                let v = self.up.buf & low_mask(bits);
                self.up.buf = self.up.buf.checked_shr(bits).unwrap_or(0);
                self.up.nbits -= bits;
                Some(v)
            };
            let addr = if u.cl >= u.wl {
                u.base + (u.k / u.wl) * u.cl + pos
            } else {
                u.base + u.k
            };
            let row = pos.min(3) as usize;
            let data = raw.map(|v| expand(v, u.vn, u.vl, u.usn));
            self.write_vector(vu, addr, row, data, u.masked);
            self.up.k += 1;
            self.num = self.up.n - self.up.k;
            progress = true;
        }
        // Padding words up to the 32-bit boundary.
        while self.up.words_left > 0 {
            let Some(_) = self.fifo.pop_front() else {
                return (progress, false);
            };
            progress = true;
            self.up.words_left -= 1;
        }
        (progress, true)
    }

    /// One UNPACK output vector through the mask and the addition mode.
    fn write_vector(
        &mut self,
        vu: &mut Vu,
        addr: u32,
        row: usize,
        data: Option<[u32; 4]>,
        masked: bool,
    ) {
        let o = ((addr & vu.qw_mask()) * 16) as usize;
        for j in 0..4 {
            let m = if masked {
                (self.mask >> ((row * 4 + j) * 2)) & 3
            } else {
                0
            };
            let v = match (m, data) {
                (0, Some(d)) => match self.mode {
                    1 => d[j].wrapping_add(self.r[j]),
                    2 => {
                        let s = d[j].wrapping_add(self.r[j]);
                        self.r[j] = s;
                        s
                    }
                    _ => d[j],
                },
                (0, None) => fill_value(self, j),
                (1, _) => self.r[j],
                (2, _) => self.c[row],
                _ => continue,
            };
            let a = o + j * 4;
            vu.data[a..a + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(self.unit);
        w.u32s(&self.fifo.iter().copied().collect::<Vec<_>>());
        for v in [
            self.stat, self.err, self.mark, self.cycle, self.mode, self.num, self.mask, self.code,
            self.itops, self.base, self.ofst, self.tops, self.itop, self.top,
        ] {
            w.u32(v);
        }
        w.u32s(&self.r);
        w.u32s(&self.c);
        w.bool(self.mskpath3);
        w.bool(self.irq);
        let (tag, a, b) = match self.state {
            State::Idle => (0u8, 0, 0),
            State::Wait(x) => (1, x as u32, 0),
            State::StMask => (2, 0, 0),
            State::StRow(i) => (3, i as u32, 0),
            State::StCol(i) => (4, i as u32, 0),
            State::Mpg { addr, left } => (5, addr, left),
            State::Direct { left } => (6, left, 0),
            State::Unpack => (7, 0, 0),
        };
        w.u8(tag);
        w.u32(a);
        w.u32(b);
        let u = &self.up;
        for v in [
            u.base,
            u.k,
            u.n,
            u.vn,
            u.vl,
            u.usn as u32,
            u.masked as u32,
            u.cl,
            u.wl,
            u.words_left,
            u.nbits,
        ] {
            w.u32(v);
        }
        w.u64(u.buf as u64);
        w.u64((u.buf >> 64) as u64);
        w.bool(self.ibit);
        w.bool(self.stop_req);
        w.u32s(&self.dq);
        w.u8(self.dn);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        let unit = r.u8()?;
        if unit != self.unit {
            return Err("vif: unit mismatch".into());
        }
        let fifo = r.u32s()?;
        if fifo.len() > self.fifo_cap_words() + 4 {
            return Err("vif: bad FIFO length".into());
        }
        self.fifo = fifo.into();
        let mut regs = [0u32; 14];
        for v in regs.iter_mut() {
            *v = r.u32()?;
        }
        [
            self.stat, self.err, self.mark, self.cycle, self.mode, self.num, self.mask, self.code,
            self.itops, self.base, self.ofst, self.tops, self.itop, self.top,
        ] = regs;
        let rr = r.u32s()?;
        let cc = r.u32s()?;
        if rr.len() != 4 || cc.len() != 4 {
            return Err("vif: bad row / column registers".into());
        }
        self.r.copy_from_slice(&rr);
        self.c.copy_from_slice(&cc);
        self.mskpath3 = r.bool()?;
        self.irq = r.bool()?;
        let tag = r.u8()?;
        let a = r.u32()?;
        let b = r.u32()?;
        self.state = match tag {
            0 => State::Idle,
            1 => State::Wait(match a {
                0 => Wait::VuIdle,
                1 => Wait::Flush,
                2 => Wait::FlushA,
                3 => Wait::PathsThenStart,
                4 => Wait::NoP3Image,
                _ => return Err("vif: bad wait state".into()),
            }),
            2 => State::StMask,
            3 if a < 4 => State::StRow(a as u8),
            4 if a < 4 => State::StCol(a as u8),
            5 => State::Mpg { addr: a, left: b },
            6 => State::Direct { left: a },
            7 => State::Unpack,
            _ => return Err("vif: bad command state".into()),
        };
        let mut u = [0u32; 11];
        for v in u.iter_mut() {
            *v = r.u32()?;
        }
        let lo = r.u64()? as u128;
        let hi = r.u64()? as u128;
        self.up = Up {
            base: u[0],
            k: u[1],
            n: u[2],
            vn: u[3] & 3,
            vl: u[4] & 3,
            usn: u[5] != 0,
            masked: u[6] != 0,
            cl: u[7],
            wl: u[8],
            words_left: u[9],
            nbits: u[10].min(128),
            buf: lo | hi << 64,
        };
        if self.state == State::Unpack && (self.up.wl == 0 || self.up.vl > 3) {
            return Err("vif: bad UNPACK state".into());
        }
        self.ibit = r.bool()?;
        self.stop_req = r.bool()?;
        let dq = r.u32s()?;
        if dq.len() != 4 {
            return Err("vif: bad DIRECT buffer".into());
        }
        self.dq.copy_from_slice(&dq);
        self.dn = r.u8()?.min(4);
        Ok(())
    }
}

/// The low `bits` bits set (1..=128).
fn low_mask(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// (CL, WL) from CYCLE. Assumption: WL = 0 is treated as CL = WL = 1
/// (contiguous writes, mask row 0); the manual leaves it undefined.
pub fn cycle_regs(cycle: u32) -> (u32, u32) {
    let cl = cycle & 0xFF;
    let wl = (cycle >> 8) & 0xFF;
    if wl == 0 { (1, 1) } else { (cl, wl) }
}

/// Input vectors an UNPACK of `n` written vectors consumes: all of them
/// in skipping / plain mode (CL >= WL), CL of every WL in filling mode.
pub fn data_vectors(n: u32, cl: u32, wl: u32) -> u32 {
    if cl >= wl {
        n
    } else {
        (n / wl) * cl + (n % wl).min(cl)
    }
}

/// Bits of one input vector: (vn + 1) elements of 32 >> vl bits; V4-5
/// is 16 bits.
pub fn vector_bits(vn: u32, vl: u32) -> u32 {
    if vl == 3 { 16 } else { (vn + 1) * (32 >> vl) }
}

/// Expands one packed input vector to x y z w. S: the value in all four
/// fields. Assumption: the fields V2 (z, w) and V3 (w) do not supply are
/// written as 0 (the manual calls them indeterminate).
pub fn expand(raw: u128, vn: u32, vl: u32, usn: bool) -> [u32; 4] {
    if vl == 3 {
        let v = raw as u32;
        return [
            (v & 0x1F) << 3,
            ((v >> 5) & 0x1F) << 3,
            ((v >> 10) & 0x1F) << 3,
            ((v >> 15) & 1) << 7,
        ];
    }
    let eb = 32 >> vl;
    let el = |i: u32| -> u32 {
        let v = (raw >> (i * eb)) as u32;
        match eb {
            32 => v,
            16 if usn => v & 0xFFFF,
            16 => v as u16 as i16 as i32 as u32,
            _ if usn => v & 0xFF,
            _ => v as u8 as i8 as i32 as u32,
        }
    };
    match vn {
        0 => [el(0); 4],
        1 => [el(0), el(1), 0, 0],
        2 => [el(0), el(1), el(2), 0],
        _ => [el(0), el(1), el(2), el(3)],
    }
}

/// Assumption: in filling write (CL < WL) the positions past CL have no
/// input data; a field whose mask selects "data" there takes the row
/// register R (as if the mask said 01).
fn fill_value(v: &Vif, field: usize) -> u32 {
    v.r[field]
}
