//! PlayStation 2 vector units VU0 / VU1, written from the VU User's
//! Manual (and the EE User's Manual for the COP2 / VIF side).
//!
//! One [`Vu`] type serves both units (`unit` 0 or 1): micro mode runs
//! 64-bit instruction pairs from the unit's micro memory with the
//! documented pipeline (FMAC latency 4 with data-hazard stalls, the FDIV
//! Q pipeline, the EFU P pipeline, delayed flag visibility, branch delay
//! slots, the I / E / M / D / T bits); macro mode ([`Vu::macro_op`])
//! executes VU0's COP2 instructions as the EE fetches them.
//!
//! Timing model: every unit keeps its own clock [`Vu::cycle`]. A pair
//! issues when all its sources are ready (one pair per cycle otherwise);
//! a VF write issued at cycle t is readable from cycle t + 4, a Q result
//! from t + 7 / 13, a P result from t + the EFU latency, MAC / status /
//! clip results from t + 4. Reads of Q, P and the flags never stall: they
//! see the value of the last operation that has completed. WAITQ / WAITP
//! and a new FDIV / EFU operation stall until the previous one is done
//! (EFU: until one cycle before, its throughput). See the `assumption`
//! comments and constants for everything the manual leaves open.

pub mod decode;
mod disasm;
pub mod efu;
pub mod float;
#[cfg(test)]
mod tests;

pub use decode::{Lower, Upper, decode_lower, decode_upper};
pub use disasm::{disasm_lower, disasm_pair, disasm_upper};

use aruan_snap::{Reader, Writer};
use decode::{Cond, FcOp, FlOp, Fmac, IOp, Src, fbit};
use float::FRes;

/// FMAC (and lower-pipe VF write) latency.
pub const FMAC_LATENCY: u64 = 4;
/// Latency after which MAC / status / clipping results become visible.
pub const FLAG_LATENCY: u64 = 4;
pub const DIV_LATENCY: u64 = 7;
pub const SQRT_LATENCY: u64 = 7;
pub const RSQRT_LATENCY: u64 = 13;

/// Upper-word control bits.
pub const I_BIT: u32 = 1 << 31;
pub const E_BIT: u32 = 1 << 30;
pub const M_BIT: u32 = 1 << 29;
pub const D_BIT: u32 = 1 << 28;
pub const T_BIT: u32 = 1 << 27;

/// Assumption: with the I bit set, the upper instruction of the same pair
/// still reads the previous I (the new value is visible from the next
/// pair).
pub const IBIT_UPPER_SEES_NEW_I: bool = false;

/// Assumption: VU0 decodes data addresses modulo 0x800 quadwords; the
/// quadwords 0x400-0x43F of that space are VU1's registers (see
/// [`Vu::reg_read`]), everything else wraps into the 4 KiB data memory.
pub const VU0_ADDR_SPACE: u32 = 0x800;
pub const VU1_WINDOW: std::ops::Range<u32> = 0x400..0x440;

/// Assumption: RNEXT steps a 23-bit maximal-length LFSR,
/// x^23 + x^5 + 1 (the manual only says "M series"). An all-zero state
/// stays zero.
pub const fn rnext_step(r: u32) -> u32 {
    let s = r & 0x7F_FFFF;
    let fb = ((s >> 22) ^ (s >> 4)) & 1;
    (((s << 1) | fb) & 0x7F_FFFF) | 0x3F80_0000
}

/// Why [`Vu::run`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VuStop {
    /// The unit was not running.
    Idle,
    /// The cycle budget is used up; the unit is still running.
    Budget,
    /// The program ended (E bit + its delay slot).
    Ended,
    /// A pair with the D bit ran while debug breaks are enabled
    /// ([`Vu::de`]); the unit stopped, the system raises the interrupt.
    DBit,
    /// Same for the T bit and [`Vu::te`].
    TBit,
}

/// What the unit needs from the rest of the machine.
pub trait VuHost {
    /// XGKICK (VU1): a GIF packet starts at quadword `qaddr` (already
    /// wrapped to the data memory) of `data`.
    fn xgkick(&mut self, data: &[u8], qaddr: u16);
    /// VU0 data reads of quadwords 0x400-0x43F: VU1's registers.
    fn vu1_read(&mut self, qaddr: u16) -> [u32; 4];
    fn vu1_write(&mut self, qaddr: u16, v: [u32; 4]);
}

/// A host with nothing attached (no GIF, reads of VU1 give zero).
pub struct NullHost;

impl VuHost for NullHost {
    fn xgkick(&mut self, _: &[u8], _: u16) {}
    fn vu1_read(&mut self, _: u16) -> [u32; 4] {
        [0; 4]
    }
    fn vu1_write(&mut self, _: u16, _: [u32; 4]) {}
}

const EV_MAC: u8 = 0;
const EV_CLIP: u8 = 1;

/// A flag result in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FlagEv {
    due: u64,
    kind: u8,
    val: u32,
}

/// A Q result in flight: value and the status I / D bits (4 / 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QPend {
    due: u64,
    val: u32,
    sflags: u16,
}

/// Where an upper result goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dst {
    None,
    Vf(u8),
    Acc,
}

/// An upper operation's results, computed before the lower operation runs
/// and written after it (both read the registers as they were before the
/// pair).
struct UpOut {
    dst: Dst,
    mask: u8,
    vals: [u32; 4],
    mac: Option<u16>,
    clip: Option<u32>,
}

impl UpOut {
    const NONE: UpOut = UpOut {
        dst: Dst::None,
        mask: 0,
        vals: [0; 4],
        mac: None,
        clip: None,
    };
}

#[derive(Clone)]
pub struct Vu {
    /// 0 = VU0, 1 = VU1.
    pub unit: u8,
    /// VF registers as float bit patterns, fields x y z w.
    pub vf: [[u32; 4]; 32],
    pub vi: [u16; 16],
    pub acc: [u32; 4],
    pub q: u32,
    pub p: u32,
    pub i: u32,
    /// R: 0x3F80_0000 | 23 random bits.
    pub r: u32,
    /// MAC flag: Z 3-0, S 7-4, U 11-8, O 15-12 (x is the high bit of each).
    pub mac: u16,
    /// Status: Z S U O I D (0-5) and their sticky copies (6-11).
    pub status: u16,
    /// Clipping flag: four 6-bit judgements, newest in bits 5-0.
    pub clip: u32,
    /// Program counter in instruction pairs (8 bytes).
    pub tpc: u32,
    /// CMSAR0 (control register 27): VCALLMSR start, in pairs.
    pub cmsar0: u16,
    pub micro: Vec<u8>,
    pub data: Vec<u8>,
    /// VIF TOP / ITOP, written by the VIF side (XTOP / XITOP read them).
    pub top: u16,
    pub itop: u16,
    /// Debug / trace break enables (FBRST DE / TE, owned by the system).
    pub de: bool,
    pub te: bool,
    /// Set when a pair with the M bit runs; the system clears it.
    pub m_sync: bool,
    /// The unit's clock, in cycles.
    pub cycle: u64,
    running: bool,
    ending: bool,
    branch: Option<u32>,
    vf_ready: [[u64; 4]; 32],
    q_pend: Option<QPend>,
    p_pend: Vec<(u64, u32)>,
    flag_q: Vec<FlagEv>,
}

#[inline]
fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn wr32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

/// The fs fields MR32 reads for a destination mask.
#[inline]
const fn mr32_src(dest: u8) -> u8 {
    (dest >> 1) | ((dest & 1) << 3)
}

fn mac_bits(f: usize, r: &FRes) -> u16 {
    let b = 3 - f;
    (r.z() as u16) << b
        | (r.s() as u16) << (4 + b)
        | (r.u as u16) << (8 + b)
        | (r.o as u16) << (12 + b)
}

fn apply_ev(mac: &mut u16, status: &mut u16, clip: &mut u32, ev: FlagEv) {
    if ev.kind == EV_MAC {
        let m = ev.val as u16;
        *mac = m;
        let mut zsuo = 0u16;
        for k in 0..4 {
            if (m >> (4 * k)) & 0xF != 0 {
                zsuo |= 1 << k;
            }
        }
        *status = (*status & !0xF) | zsuo | zsuo << 6;
    } else {
        *clip = ((*clip << 6) | ev.val) & 0xFF_FFFF;
    }
}

fn apply_q(q: &mut u32, status: &mut u16, p: QPend) {
    *q = p.val;
    *status = (*status & !0x30) | p.sflags | p.sflags << 6;
}

impl Vu {
    /// A unit after power-on: VU0 has 4 KiB micro + 4 KiB data memory,
    /// VU1 16 + 16 KiB.
    pub fn new(unit: u8) -> Self {
        let size = if unit == 0 { 4096 } else { 16384 };
        let mut vu = Vu {
            unit: (unit != 0) as u8,
            vf: [[0; 4]; 32],
            vi: [0; 16],
            acc: [0; 4],
            q: 0,
            p: 0,
            i: 0,
            r: 0,
            mac: 0,
            status: 0,
            clip: 0,
            tpc: 0,
            cmsar0: 0,
            micro: vec![0; size],
            data: vec![0; size],
            top: 0,
            itop: 0,
            de: false,
            te: false,
            m_sync: false,
            cycle: 0,
            running: false,
            ending: false,
            branch: None,
            vf_ready: [[0; 4]; 32],
            q_pend: None,
            p_pend: Vec::new(),
            flag_q: Vec::new(),
        };
        vu.reset();
        vu
    }

    /// Resets the registers, flags and pipeline. Assumption: the micro
    /// and data memories keep their contents (a reset is not a power
    /// cycle); [`Vu::new`] starts with them zeroed. The clock keeps
    /// counting.
    pub fn reset(&mut self) {
        self.vf = [[0; 4]; 32];
        self.vf[0][3] = float::ONE;
        self.vi = [0; 16];
        self.acc = [0; 4];
        self.q = 0;
        self.p = 0;
        self.i = 0;
        self.r = float::ONE;
        self.mac = 0;
        self.status = 0;
        self.clip = 0;
        self.tpc = 0;
        self.cmsar0 = 0;
        self.m_sync = false;
        self.running = false;
        self.ending = false;
        self.branch = None;
        self.vf_ready = [[0; 4]; 32];
        self.q_pend = None;
        self.p_pend.clear();
        self.flag_q.clear();
    }

    /// Mask of a micro-memory address in pairs.
    #[inline]
    pub fn pair_mask(&self) -> u32 {
        (self.micro.len() / 8 - 1) as u32
    }

    /// Mask of a data-memory address in quadwords.
    #[inline]
    pub fn qw_mask(&self) -> u32 {
        (self.data.len() / 16 - 1) as u32
    }

    /// Starts micro mode at `tpc` (in instruction pairs).
    pub fn start(&mut self, tpc: u32) {
        self.tpc = tpc & self.pair_mask();
        self.running = true;
        self.ending = false;
        self.branch = None;
    }

    /// Continues after a D / T break at the next pair (a pending branch or
    /// E-bit delay slot is kept).
    pub fn resume(&mut self) {
        self.running = true;
    }

    /// Stops micro mode at once (FBRST force break), pipeline drained.
    pub fn force_break(&mut self) {
        self.running = false;
        self.ending = false;
        self.branch = None;
        self.drain();
    }

    pub fn running(&self) -> bool {
        self.running
    }

    /// Advances the clock without running (macro mode: the EE cycles
    /// between COP2 instructions), so later stalls are not overcounted.
    pub fn idle(&mut self, cycles: u64) {
        self.cycle += cycles;
    }

    /// Runs micro mode for up to `cycles` cycles. The last pair may end a
    /// few cycles past the budget when it stalled; [`Vu::cycle`] tells.
    pub fn run(&mut self, cycles: u64, host: &mut impl VuHost) -> VuStop {
        if !self.running {
            return VuStop::Idle;
        }
        let end = self.cycle.saturating_add(cycles);
        while self.cycle < end {
            if let Some(stop) = self.step(host) {
                return stop;
            }
        }
        VuStop::Budget
    }

    /// The pair at `pc` (in pairs): (upper word, lower word).
    pub fn fetch(&self, pc: u32) -> (u32, u32) {
        let base = ((pc & self.pair_mask()) * 8) as usize;
        (rd32(&self.micro, base + 4), rd32(&self.micro, base))
    }

    fn step(&mut self, host: &mut impl VuHost) -> Option<VuStop> {
        let mask = self.pair_mask();
        let pc = self.tpc & mask;
        let (uw, lw) = self.fetch(pc);
        let up = decode_upper(uw);
        let ibit = uw & I_BIT != 0;
        let lo = if ibit { Lower::Nop } else { decode_lower(lw) };
        let stall = self.stall_for(&up, &lo);
        self.cycle += stall;
        self.settle();
        let issue = self.cycle;
        if ibit && IBIT_UPPER_SEES_NEW_I {
            self.i = lw;
        }
        let out = self.upper_compute(&up);
        let mut target = None;
        if ibit {
            self.i = lw;
        } else {
            target = self.exec_lower(lo, issue, pc, &out, host);
        }
        self.commit_upper(&out, issue);
        self.cycle += 1;
        let next = self.branch.take().unwrap_or(pc + 1) & mask;
        if let Some(t) = target {
            self.branch = Some(t & mask);
        }
        self.tpc = next;
        if uw & M_BIT != 0 {
            self.m_sync = true;
        }
        if self.ending {
            // Assumption: results still in flight when a program ends
            // land at once.
            self.ending = false;
            self.running = false;
            self.branch = None;
            self.drain();
            return Some(VuStop::Ended);
        }
        if uw & E_BIT != 0 {
            self.ending = true;
        }
        if uw & D_BIT != 0 && self.de {
            self.running = false;
            return Some(VuStop::DBit);
        }
        if uw & T_BIT != 0 && self.te {
            self.running = false;
            return Some(VuStop::TBit);
        }
        None
    }

    // ---- pipeline -------------------------------------------------------

    fn ready_at(&self, reg: u8, mask: u8) -> u64 {
        if reg == 0 {
            return 0;
        }
        let r = &self.vf_ready[reg as usize];
        (0..4u8)
            .filter(|&f| mask & fbit(f) != 0)
            .map(|f| r[f as usize])
            .max()
            .unwrap_or(0)
    }

    /// Stall cycles before a pair can issue at the current cycle.
    fn stall_for(&self, up: &Upper, lo: &Lower) -> u64 {
        let mut until = self.cycle;
        for (r, m) in upper_srcs(up).into_iter().chain(lower_srcs(lo)) {
            until = until.max(self.ready_at(r, m));
        }
        match lo {
            Lower::Div { .. } | Lower::Sqrt { .. } | Lower::Rsqrt { .. } | Lower::Waitq => {
                if let Some(q) = self.q_pend {
                    until = until.max(q.due);
                }
            }
            Lower::Efu { .. } if self.unit == 1 => {
                // Throughput = latency - 1: the next may issue one cycle
                // before the previous result lands.
                if let Some(&(due, _)) = self.p_pend.last() {
                    until = until.max(due - 1);
                }
            }
            Lower::Waitp => {
                if let Some(&(due, _)) = self.p_pend.last() {
                    until = until.max(due);
                }
            }
            _ => {}
        }
        until - self.cycle
    }

    /// Lands every result due at or before the current cycle.
    fn settle(&mut self) {
        let now = self.cycle;
        let n = self.flag_q.iter().take_while(|e| e.due <= now).count();
        for k in 0..n {
            let ev = self.flag_q[k];
            apply_ev(&mut self.mac, &mut self.status, &mut self.clip, ev);
        }
        self.flag_q.drain(..n);
        if let Some(q) = self.q_pend
            && q.due <= now
        {
            apply_q(&mut self.q, &mut self.status, q);
            self.q_pend = None;
        }
        while let Some(&(due, v)) = self.p_pend.first() {
            if due > now {
                break;
            }
            self.p = v;
            self.p_pend.remove(0);
        }
    }

    /// Lands everything in flight now.
    pub fn drain(&mut self) {
        for ev in std::mem::take(&mut self.flag_q) {
            apply_ev(&mut self.mac, &mut self.status, &mut self.clip, ev);
        }
        if let Some(q) = self.q_pend.take() {
            apply_q(&mut self.q, &mut self.status, q);
        }
        if let Some(&(_, v)) = self.p_pend.last() {
            self.p = v;
        }
        self.p_pend.clear();
        self.vf_ready = [[0; 4]; 32];
    }

    /// (MAC, status, clip, Q, P) with everything in flight landed,
    /// without changing the unit.
    fn drained_view(&self) -> (u16, u16, u32, u32, u32) {
        let (mut mac, mut status, mut clip, mut q) = (self.mac, self.status, self.clip, self.q);
        for &ev in &self.flag_q {
            apply_ev(&mut mac, &mut status, &mut clip, ev);
        }
        if let Some(p) = self.q_pend {
            apply_q(&mut q, &mut status, p);
        }
        let p = self.p_pend.last().map_or(self.p, |&(_, v)| v);
        (mac, status, clip, q, p)
    }

    /// Cycles until every result in flight has landed (0 when settled).
    pub fn pending_cycles(&self) -> u64 {
        let mut until = self.cycle;
        for r in &self.vf_ready {
            for &d in r {
                until = until.max(d);
            }
        }
        for e in &self.flag_q {
            until = until.max(e.due);
        }
        if let Some(q) = self.q_pend {
            until = until.max(q.due);
        }
        if let Some(&(d, _)) = self.p_pend.last() {
            until = until.max(d);
        }
        until - self.cycle
    }

    // ---- upper ----------------------------------------------------------

    fn upper_compute(&self, up: &Upper) -> UpOut {
        match *up {
            Upper::Arith {
                op,
                src,
                acc,
                dest,
                fd,
                fs,
                ft,
            } => {
                let a = self.vf[fs as usize];
                let b = self.vf[ft as usize];
                let mut vals = [0u32; 4];
                let mut mac = 0u16;
                for f in 0..4 {
                    if dest & fbit(f as u8) == 0 {
                        continue;
                    }
                    let bv = match src {
                        Src::Ft => b[f],
                        Src::Bc(c) => b[c as usize],
                        Src::Q => self.q,
                        Src::I => self.i,
                    };
                    let r = match op {
                        Fmac::Add => float::add(a[f], bv),
                        Fmac::Sub => float::sub(a[f], bv),
                        Fmac::Mul => float::mul(a[f], bv),
                        Fmac::Madd => float::madd(self.acc[f], a[f], bv),
                        Fmac::Msub => float::msub(self.acc[f], a[f], bv),
                        Fmac::Max => FRes::plain(float::max(a[f], bv)),
                        Fmac::Mini => FRes::plain(float::min(a[f], bv)),
                    };
                    vals[f] = r.v;
                    mac |= mac_bits(f, &r);
                }
                UpOut {
                    dst: if acc { Dst::Acc } else { Dst::Vf(fd) },
                    mask: dest,
                    vals,
                    mac: op.flags().then_some(mac),
                    clip: None,
                }
            }
            Upper::Opmula { fs, ft } | Upper::Opmsub { fs, ft, .. } => {
                let a = self.vf[fs as usize];
                let b = self.vf[ft as usize];
                let pairs = [(a[1], b[2]), (a[2], b[0]), (a[0], b[1])];
                let msub = matches!(up, Upper::Opmsub { .. });
                let mut vals = [0u32; 4];
                let mut mac = 0u16;
                for f in 0..3 {
                    let (x, y) = pairs[f];
                    let r = if msub {
                        float::msub(self.acc[f], x, y)
                    } else {
                        float::mul(x, y)
                    };
                    vals[f] = r.v;
                    mac |= mac_bits(f, &r);
                }
                let dst = match *up {
                    Upper::Opmsub { fd, .. } => Dst::Vf(fd),
                    _ => Dst::Acc,
                };
                UpOut {
                    dst,
                    mask: 0xE,
                    vals,
                    mac: Some(mac),
                    clip: None,
                }
            }
            Upper::Abs { dest, ft, fs } => self.unary(dest, ft, fs, |x| x & float::MAX),
            Upper::Ftoi { n, dest, ft, fs } => {
                self.unary(dest, ft, fs, |x| float::ftoi(x, n as u32))
            }
            Upper::Itof { n, dest, ft, fs } => {
                self.unary(dest, ft, fs, |x| float::itof(x, n as u32))
            }
            Upper::Clip { fs, ft } => {
                let a = self.vf[fs as usize];
                let w = float::mag(self.vf[ft as usize][3]);
                let mut bits = 0u32;
                for c in 0..3 {
                    if float::mag(a[c]) > w {
                        let b = if a[c] & float::SIGN != 0 { 2 } else { 1 };
                        bits |= b << (2 * c);
                    }
                }
                UpOut {
                    clip: Some(bits),
                    ..UpOut::NONE
                }
            }
            Upper::Nop | Upper::Invalid(_) => UpOut::NONE,
        }
    }

    fn unary(&self, dest: u8, ft: u8, fs: u8, f: impl Fn(u32) -> u32) -> UpOut {
        let a = self.vf[fs as usize];
        let mut vals = [0u32; 4];
        for k in 0..4 {
            if dest & fbit(k as u8) != 0 {
                vals[k] = f(a[k]);
            }
        }
        UpOut {
            dst: Dst::Vf(ft),
            mask: dest,
            vals,
            mac: None,
            clip: None,
        }
    }

    fn commit_upper(&mut self, o: &UpOut, issue: u64) {
        match o.dst {
            Dst::Vf(r) if r != 0 => {
                for f in 0..4 {
                    if o.mask & fbit(f as u8) != 0 {
                        self.vf[r as usize][f] = o.vals[f];
                        self.vf_ready[r as usize][f] = issue + FMAC_LATENCY;
                    }
                }
            }
            Dst::Acc => {
                for f in 0..4 {
                    if o.mask & fbit(f as u8) != 0 {
                        self.acc[f] = o.vals[f];
                    }
                }
            }
            _ => {}
        }
        if let Some(m) = o.mac {
            self.flag_q.push(FlagEv {
                due: issue + FLAG_LATENCY,
                kind: EV_MAC,
                val: m as u32,
            });
        }
        if let Some(c) = o.clip {
            self.flag_q.push(FlagEv {
                due: issue + FLAG_LATENCY,
                kind: EV_CLIP,
                val: c,
            });
        }
    }

    // ---- lower ----------------------------------------------------------

    /// Writes a lower-pipe VF result. Fields the upper instruction of the
    /// same pair writes are skipped: the upper result has priority when
    /// both name the same register (assumption for the field-wise form:
    /// only the overlapping fields of the lower write are dropped).
    fn lower_vf(&mut self, reg: u8, mask: u8, vals: [u32; 4], issue: u64, up: &UpOut) {
        if reg == 0 {
            return;
        }
        let mask = if up.dst == Dst::Vf(reg) {
            mask & !up.mask
        } else {
            mask
        };
        for f in 0..4 {
            if mask & fbit(f as u8) != 0 {
                self.vf[reg as usize][f] = vals[f];
                self.vf_ready[reg as usize][f] = issue + FMAC_LATENCY;
            }
        }
    }

    #[inline]
    fn set_vi(&mut self, r: u8, v: u16) {
        if r != 0 {
            self.vi[r as usize] = v;
        }
    }

    fn vu1_window(&self, addr: u32) -> Option<u16> {
        if self.unit != 0 {
            return None;
        }
        let a = addr % VU0_ADDR_SPACE;
        VU1_WINDOW.contains(&a).then_some(a as u16)
    }

    /// Reads the quadword at `addr` (quadwords, wrapped).
    pub fn load_qw(&self, addr: u32, host: &mut impl VuHost) -> [u32; 4] {
        if let Some(a) = self.vu1_window(addr) {
            return host.vu1_read(a);
        }
        let base = ((addr & self.qw_mask()) * 16) as usize;
        [0, 1, 2, 3].map(|f| rd32(&self.data, base + 4 * f))
    }

    /// Writes the fields of `mask` at `addr` (quadwords, wrapped).
    pub fn store_qw(&mut self, addr: u32, v: [u32; 4], mask: u8, host: &mut impl VuHost) {
        if let Some(a) = self.vu1_window(addr) {
            let mut cur = host.vu1_read(a);
            for f in 0..4 {
                if mask & fbit(f as u8) != 0 {
                    cur[f] = v[f];
                }
            }
            host.vu1_write(a, cur);
            return;
        }
        let base = ((addr & self.qw_mask()) * 16) as usize;
        for f in 0..4 {
            if mask & fbit(f as u8) != 0 {
                wr32(&mut self.data, base + 4 * f, v[f]);
            }
        }
    }

    /// Integer load: the lower 16 bits of the first field named by `dest`
    /// (assumption: x first when several are named; none named = no load).
    fn int_load(&mut self, dest: u8, it: u8, addr: u32, host: &mut impl VuHost) {
        if let Some(f) = (0..4u8).find(|&f| dest & fbit(f) != 0) {
            let v = self.load_qw(addr, host)[f as usize];
            self.set_vi(it, v as u16);
        }
    }

    fn exec_lower(
        &mut self,
        lo: Lower,
        issue: u64,
        pc: u32,
        up: &UpOut,
        host: &mut impl VuHost,
    ) -> Option<u32> {
        let vi = |s: &Self, r: u8| s.vi[r as usize];
        let addr = |s: &Self, r: u8, imm: i16| (vi(s, r) as i32).wrapping_add(imm as i32) as u32;
        match lo {
            Lower::Nop | Lower::Invalid(_) | Lower::Waitq | Lower::Waitp => {}
            Lower::Lq { dest, ft, is, imm } => {
                let v = self.load_qw(addr(self, is, imm), host);
                self.lower_vf(ft, dest, v, issue, up);
            }
            Lower::Sq { dest, fs, it, imm } => {
                let v = self.vf[fs as usize];
                self.store_qw(addr(self, it, imm), v, dest, host);
            }
            Lower::Ilw { dest, it, is, imm } => {
                let a = addr(self, is, imm);
                self.int_load(dest, it, a, host);
            }
            Lower::Isw { dest, it, is, imm } => {
                let a = addr(self, is, imm);
                let v = vi(self, it) as u32;
                self.store_qw(a, [v; 4], dest, host);
            }
            Lower::Ilwr { dest, it, is } => {
                let a = vi(self, is) as u32;
                self.int_load(dest, it, a, host);
            }
            Lower::Iswr { dest, it, is } => {
                let a = vi(self, is) as u32;
                let v = vi(self, it) as u32;
                self.store_qw(a, [v; 4], dest, host);
            }
            Lower::Iaddiu { it, is, imm } => self.set_vi(it, vi(self, is).wrapping_add(imm)),
            Lower::Isubiu { it, is, imm } => self.set_vi(it, vi(self, is).wrapping_sub(imm)),
            Lower::Iaddi { it, is, imm } => self.set_vi(it, vi(self, is).wrapping_add(imm as u16)),
            Lower::Ialu { op, id, is, it } => {
                let (a, b) = (vi(self, is), vi(self, it));
                let v = match op {
                    IOp::Add => a.wrapping_add(b),
                    IOp::Sub => a.wrapping_sub(b),
                    IOp::And => a & b,
                    IOp::Or => a | b,
                };
                self.set_vi(id, v);
            }
            Lower::Fc { op, imm } => {
                let c = self.clip & 0xFF_FFFF;
                match op {
                    FcOp::Set => self.clip = imm,
                    FcOp::Eq => self.vi[1] = (c == imm) as u16,
                    FcOp::And => self.vi[1] = (c & imm != 0) as u16,
                    FcOp::Or => self.vi[1] = ((c | imm) == 0xFF_FFFF) as u16,
                }
            }
            Lower::Fcget { it } => self.set_vi(it, (self.clip & 0xFFF) as u16),
            Lower::Fs { op, it, imm } => {
                let s = self.status & 0xFFF;
                let v = match op {
                    FlOp::Eq => (s == imm) as u16,
                    FlOp::And => s & imm,
                    FlOp::Or => s | imm,
                };
                self.set_vi(it, v);
            }
            Lower::Fsset { imm } => self.status = (self.status & 0x3F) | (imm & 0xFC0),
            Lower::Fm { op, it, is } => {
                let (m, b) = (self.mac, vi(self, is));
                let v = match op {
                    FlOp::Eq => (m == b) as u16,
                    FlOp::And => m & b,
                    FlOp::Or => m | b,
                };
                self.set_vi(it, v);
            }
            Lower::Br { cond, it, is, imm } => {
                let (a, b) = (vi(self, is), vi(self, it));
                let s = a as i16;
                let taken = match cond {
                    Cond::Always => true,
                    Cond::Eq => a == b,
                    Cond::Ne => a != b,
                    Cond::Ltz => s < 0,
                    Cond::Gtz => s > 0,
                    Cond::Lez => s <= 0,
                    Cond::Gez => s >= 0,
                };
                if taken {
                    return Some((pc as i32 + 1 + imm as i32) as u32);
                }
            }
            Lower::Bal { it, imm } => {
                self.set_vi(it, ((pc + 2) & self.pair_mask()) as u16);
                return Some((pc as i32 + 1 + imm as i32) as u32);
            }
            Lower::Jr { is } => return Some(vi(self, is) as u32),
            Lower::Jalr { it, is } => {
                let t = vi(self, is) as u32;
                self.set_vi(it, ((pc + 2) & self.pair_mask()) as u16);
                return Some(t);
            }
            Lower::Move { dest, ft, fs } => {
                let v = self.vf[fs as usize];
                self.lower_vf(ft, dest, v, issue, up);
            }
            Lower::Mr32 { dest, ft, fs } => {
                let v = self.vf[fs as usize];
                self.lower_vf(ft, dest, [v[1], v[2], v[3], v[0]], issue, up);
            }
            Lower::Lqi { dest, ft, is } => {
                let v = self.load_qw(vi(self, is) as u32, host);
                self.lower_vf(ft, dest, v, issue, up);
                self.set_vi(is, vi(self, is).wrapping_add(1));
            }
            Lower::Lqd { dest, ft, is } => {
                self.set_vi(is, vi(self, is).wrapping_sub(1));
                let v = self.load_qw(vi(self, is) as u32, host);
                self.lower_vf(ft, dest, v, issue, up);
            }
            Lower::Sqi { dest, fs, it } => {
                let v = self.vf[fs as usize];
                self.store_qw(vi(self, it) as u32, v, dest, host);
                self.set_vi(it, vi(self, it).wrapping_add(1));
            }
            Lower::Sqd { dest, fs, it } => {
                self.set_vi(it, vi(self, it).wrapping_sub(1));
                let v = self.vf[fs as usize];
                self.store_qw(vi(self, it) as u32, v, dest, host);
            }
            Lower::Div { fs, fsf, ft, ftf } => {
                let d = float::div(
                    self.vf[fs as usize][fsf as usize],
                    self.vf[ft as usize][ftf as usize],
                );
                self.start_fdiv(d, issue + DIV_LATENCY);
            }
            Lower::Sqrt { ft, ftf } => {
                let d = float::sqrt(self.vf[ft as usize][ftf as usize]);
                self.start_fdiv(d, issue + SQRT_LATENCY);
            }
            Lower::Rsqrt { fs, fsf, ft, ftf } => {
                let d = float::rsqrt(
                    self.vf[fs as usize][fsf as usize],
                    self.vf[ft as usize][ftf as usize],
                );
                self.start_fdiv(d, issue + RSQRT_LATENCY);
            }
            Lower::Mtir { it, fs, fsf } => {
                self.set_vi(it, self.vf[fs as usize][fsf as usize] as u16)
            }
            Lower::Mfir { dest, ft, is } => {
                let v = vi(self, is) as i16 as i32 as u32;
                self.lower_vf(ft, dest, [v; 4], issue, up);
            }
            Lower::Rnext { dest, ft } => {
                self.r = rnext_step(self.r);
                let v = self.r;
                self.lower_vf(ft, dest, [v; 4], issue, up);
            }
            Lower::Rget { dest, ft } => {
                let v = self.r;
                self.lower_vf(ft, dest, [v; 4], issue, up);
            }
            Lower::Rinit { fs, fsf } => {
                self.r = float::ONE | (self.vf[fs as usize][fsf as usize] & 0x7F_FFFF);
            }
            Lower::Rxor { fs, fsf } => {
                self.r = float::ONE | ((self.r ^ self.vf[fs as usize][fsf as usize]) & 0x7F_FFFF);
            }
            Lower::Mfp { dest, ft } => {
                let v = self.p;
                self.lower_vf(ft, dest, [v; 4], issue, up);
            }
            Lower::Xtop { it } => {
                // Assumption: VU0 has no TOP; XTOP reads 0 there.
                let v = if self.unit == 1 { self.top & 0x3FF } else { 0 };
                self.set_vi(it, v);
            }
            Lower::Xitop { it } => {
                let m = if self.unit == 1 { 0x3FF } else { 0xFF };
                self.set_vi(it, self.itop & m);
            }
            Lower::Xgkick { is } => {
                // Assumption: XGKICK on VU0 (no GIF path) does nothing.
                if self.unit == 1 {
                    let a = (vi(self, is) as u32 & self.qw_mask()) as u16;
                    host.xgkick(&self.data, a);
                }
            }
            Lower::Efu { op, fs, fsf } => {
                // Assumption: VU0 has no EFU; its EFU opcodes do nothing.
                if self.unit == 1 {
                    let v = efu::eval(op, self.vf[fs as usize], fsf as usize);
                    self.p_pend.push((issue + op.latency(), v));
                }
            }
        }
        None
    }

    fn start_fdiv(&mut self, d: float::Div, due: u64) {
        let sflags = (d.invalid as u16) << 4 | (d.div0 as u16) << 5;
        self.q_pend = Some(QPend {
            due,
            val: d.v,
            sflags,
        });
    }

    // ---- macro mode -----------------------------------------------------

    /// Executes one COP2 instruction with the CO bit set (opcode 0x12,
    /// bit 25) as fetched by the EE and returns its cycle cost (1 + the
    /// stall cycles). VU0 data accesses to the VU1 window read zero /
    /// are dropped here; use [`Vu::macro_op_with`] to route them.
    ///
    /// Encodings (EE Core Instruction Set Manual, COP2 macro
    /// instructions; VU User's Manual, "Macro Instruction Reference"):
    /// bits 24-0 equal the micro upper-word encodings for funct 0x00-0x2F
    /// (VADD..VMINI, all bc / q / i forms, VOPMSUB) and for the second
    /// table under funct 0x3C-0x3F with code 0x00-0x2F (VADDA..,
    /// VITOF / VFTOI, VABS, VCLIP, VOPMULA, VNOP); funct 0x30 VIADD,
    /// 0x31 VISUB, 0x32 VIADDI, 0x34 VIAND, 0x35 VIOR equal the lower
    /// register form; 0x38 VCALLMS (imm15 in bits 20-6, start address in
    /// pairs), 0x39 VCALLMSR (start at CMSAR0); second-table codes
    /// 0x30-0x43 equal the lower extended form: VMOVE, VMR32, VLQI, VSQI,
    /// VLQD, VSQD, VDIV, VSQRT, VRSQRT, VWAITQ, VMTIR, VMFIR, VILWR,
    /// VISWR, VRNEXT, VRGET, VRINIT, VRXOR. Anything else costs 1 cycle
    /// and does nothing. QMFC2 / QMTC2 / CFC2 / CTC2 / BC2x / LQC2 / SQC2
    /// are EE-side (they move data; use [`Vu::vf`], [`Vu::cfc2`],
    /// [`Vu::ctc2`]). The caller must not issue these while VU0 runs in
    /// micro mode (the EE waits for it; see [`Vu::running`]).
    pub fn macro_op(&mut self, op: u32) -> u32 {
        self.macro_op_with(op, &mut NullHost)
    }

    /// [`Vu::macro_op`] with a host for the VU1 register window.
    pub fn macro_op_with(&mut self, op: u32, host: &mut impl VuHost) -> u32 {
        if op >> 25 != (0x12 << 1 | 1) {
            return 1;
        }
        let low = op & 0x01FF_FFFF;
        let (up, lo) = match op & 0x3F {
            0x00..=0x2F => (decode_upper(low), Lower::Nop),
            0x30 | 0x31 | 0x32 | 0x34 | 0x35 => (Upper::Nop, decode::decode_lower_reg(low)),
            0x38 => {
                self.start((op >> 6) & 0x7FFF);
                return 1;
            }
            0x39 => {
                self.start(self.cmsar0 as u32);
                return 1;
            }
            0x3C..=0x3F => {
                let code = ((op >> 6) & 0x1F) << 2 | (op & 3);
                match code {
                    0x00..=0x2F => (decode_upper(low), Lower::Nop),
                    0x30..=0x43 => (Upper::Nop, decode::decode_lower_reg(low)),
                    _ => return 1,
                }
            }
            _ => return 1,
        };
        let stall = self.stall_for(&up, &lo);
        self.cycle += stall;
        self.settle();
        let issue = self.cycle;
        let out = self.upper_compute(&up);
        self.exec_lower(lo, issue, 0, &out, host);
        self.commit_upper(&out, issue);
        self.cycle += 1;
        (1 + stall) as u32
    }

    /// CFC2: control registers 0-15 (VI), 16 status, 17 MAC, 18 clipping,
    /// 20 R, 21 I, 22 Q, 26 TPC, 27 CMSAR0. Results in flight are seen as
    /// landed (assumption: the EE interlocks on COP2 control reads). 28
    /// FBRST, 29 VPU-STAT and 31 CMSAR1 belong to the system (they span
    /// both units) and read 0 here, like the reserved numbers.
    pub fn cfc2(&self, reg: u32) -> u32 {
        let (mac, status, clip, q, _) = self.drained_view();
        match reg {
            0..=15 => self.vi[reg as usize] as u32,
            16 => status as u32,
            17 => mac as u32,
            18 => clip,
            20 => self.r,
            21 => self.i,
            22 => q,
            26 => self.tpc,
            27 => self.cmsar0 as u32,
            _ => 0,
        }
    }

    /// CTC2 for the unit-local control registers (see [`Vu::cfc2`]). The
    /// pipeline is drained first. VI0, MAC (17) and TPC (26) are read
    /// only; status keeps bits 5-0 and takes the sticky bits 11-6
    /// (assumption: like FSSET); R keeps its 0x3F80_0000 exponent
    /// (assumption: like RINIT).
    pub fn ctc2(&mut self, reg: u32, v: u32) {
        self.drain();
        match reg {
            1..=15 => self.vi[reg as usize] = v as u16,
            16 => self.status = (self.status & 0x3F) | (v as u16 & 0xFC0),
            18 => self.clip = v & 0xFF_FFFF,
            20 => self.r = float::ONE | (v & 0x7F_FFFF),
            21 => self.i = v,
            22 => self.q = v,
            27 => self.cmsar0 = v as u16,
            _ => {}
        }
    }

    /// VU1's registers as VU0 sees them at data quadwords 0x400-0x43F
    /// (`qaddr` low 6 bits): 0x400-0x41F VF00-VF31, 0x420-0x42F VI00-VI15
    /// (in x, zero-extended), 0x420 + n for control register n >= 16:
    /// 0x430 status, 0x431 MAC, 0x432 clipping, 0x434 R, 0x435 I,
    /// 0x436 Q, 0x437 P, 0x43A TPC (in x); the rest reads 0. A host
    /// implements [`VuHost::vu1_read`] with this on VU1.
    pub fn reg_read(&self, qaddr: u16) -> [u32; 4] {
        let n = (qaddr & 0x3F) as usize;
        match n {
            0..=31 => self.vf[n],
            32..=47 => [self.vi[n - 32] as u32, 0, 0, 0],
            55 => [self.drained_view().4, 0, 0, 0],
            59 => [0; 4],
            _ => [self.cfc2((n - 32) as u32), 0, 0, 0],
        }
    }

    /// Writes for [`Vu::reg_read`]'s map: VF01-VF31, VI01-VI15, and the
    /// control registers writable through [`Vu::ctc2`] plus P (0x437).
    pub fn reg_write(&mut self, qaddr: u16, v: [u32; 4]) {
        let n = (qaddr & 0x3F) as usize;
        match n {
            0 => {}
            1..=31 => self.vf[n] = v,
            32..=47 => self.ctc2((n - 32) as u32, v[0] & 0xFFFF),
            55 => {
                self.drain();
                self.p = v[0];
            }
            59 => {}
            _ => self.ctc2((n - 32) as u32, v[0]),
        }
    }

    // ---- savestate ------------------------------------------------------

    const STATE_VERSION: u8 = 1;

    /// Saves registers, memories and the whole pipeline state.
    pub fn save(&self, w: &mut Writer) {
        w.u8(Self::STATE_VERSION);
        w.u8(self.unit);
        for r in &self.vf {
            for &x in r {
                w.u32(x);
            }
        }
        w.u16s(&self.vi);
        for &x in &self.acc {
            w.u32(x);
        }
        for x in [self.q, self.p, self.i, self.r, self.clip, self.tpc] {
            w.u32(x);
        }
        w.u16(self.mac);
        w.u16(self.status);
        w.u16(self.cmsar0);
        w.u16(self.top);
        w.u16(self.itop);
        w.bool(self.de);
        w.bool(self.te);
        w.bool(self.m_sync);
        w.u64(self.cycle);
        w.bool(self.running);
        w.bool(self.ending);
        w.bool(self.branch.is_some());
        w.u32(self.branch.unwrap_or(0));
        for r in &self.vf_ready {
            for &x in r {
                w.u64(x);
            }
        }
        w.bool(self.q_pend.is_some());
        let q = self.q_pend.unwrap_or(QPend {
            due: 0,
            val: 0,
            sflags: 0,
        });
        w.u64(q.due);
        w.u32(q.val);
        w.u16(q.sflags);
        w.u32(self.p_pend.len() as u32);
        for &(d, v) in &self.p_pend {
            w.u64(d);
            w.u32(v);
        }
        w.u32(self.flag_q.len() as u32);
        for e in &self.flag_q {
            w.u64(e.due);
            w.u8(e.kind);
            w.u32(e.val);
        }
        w.bytes(&self.micro);
        w.bytes(&self.data);
    }

    /// Loads what [`Vu::save`] wrote (into a unit of the same kind).
    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        if r.u8()? != Self::STATE_VERSION {
            return Err("VU savestate version mismatch".into());
        }
        if r.u8()? != self.unit {
            return Err("VU savestate is for the other unit".into());
        }
        for reg in self.vf.iter_mut() {
            for x in reg.iter_mut() {
                *x = r.u32()?;
            }
        }
        self.vf[0] = [0, 0, 0, float::ONE];
        r.u16s_into(&mut self.vi)?;
        self.vi[0] = 0;
        for x in self.acc.iter_mut() {
            *x = r.u32()?;
        }
        self.q = r.u32()?;
        self.p = r.u32()?;
        self.i = r.u32()?;
        self.r = r.u32()?;
        self.clip = r.u32()?;
        self.tpc = r.u32()?;
        self.mac = r.u16()?;
        self.status = r.u16()?;
        self.cmsar0 = r.u16()?;
        self.top = r.u16()?;
        self.itop = r.u16()?;
        self.de = r.bool()?;
        self.te = r.bool()?;
        self.m_sync = r.bool()?;
        self.cycle = r.u64()?;
        self.running = r.bool()?;
        self.ending = r.bool()?;
        let has_branch = r.bool()?;
        let b = r.u32()?;
        self.branch = has_branch.then_some(b);
        for reg in self.vf_ready.iter_mut() {
            for x in reg.iter_mut() {
                *x = r.u64()?;
            }
        }
        let has_q = r.bool()?;
        let q = QPend {
            due: r.u64()?,
            val: r.u32()?,
            sflags: r.u16()?,
        };
        self.q_pend = has_q.then_some(q);
        let n = r.u32()? as usize;
        if n > 2 {
            return Err("VU savestate: bad EFU queue".into());
        }
        self.p_pend.clear();
        for _ in 0..n {
            self.p_pend.push((r.u64()?, r.u32()?));
        }
        let n = r.u32()? as usize;
        if n > 16 {
            return Err("VU savestate: bad flag queue".into());
        }
        self.flag_q.clear();
        for _ in 0..n {
            self.flag_q.push(FlagEv {
                due: r.u64()?,
                kind: r.u8()?,
                val: r.u32()?,
            });
        }
        r.bytes_into(&mut self.micro)?;
        r.bytes_into(&mut self.data)?;
        Ok(())
    }
}

/// VF registers / fields an upper operation reads (register, field mask).
fn upper_srcs(u: &Upper) -> [(u8, u8); 2] {
    match *u {
        Upper::Arith {
            src, dest, fs, ft, ..
        } => [
            (fs, dest),
            match src {
                Src::Ft => (ft, dest),
                Src::Bc(c) => (ft, fbit(c)),
                Src::Q | Src::I => (0, 0),
            },
        ],
        Upper::Opmula { fs, ft } | Upper::Opmsub { fs, ft, .. } => [(fs, 0xE), (ft, 0xE)],
        Upper::Abs { dest, fs, .. }
        | Upper::Ftoi { dest, fs, .. }
        | Upper::Itof { dest, fs, .. } => [(fs, dest), (0, 0)],
        Upper::Clip { fs, ft } => [(fs, 0xE), (ft, 1)],
        Upper::Nop | Upper::Invalid(_) => [(0, 0); 2],
    }
}

/// VF registers / fields a lower operation reads.
fn lower_srcs(l: &Lower) -> [(u8, u8); 2] {
    match *l {
        Lower::Sq { dest, fs, .. }
        | Lower::Sqi { dest, fs, .. }
        | Lower::Sqd { dest, fs, .. }
        | Lower::Move { dest, fs, .. } => [(fs, dest), (0, 0)],
        Lower::Mr32 { dest, fs, .. } => [(fs, mr32_src(dest)), (0, 0)],
        Lower::Div { fs, fsf, ft, ftf } | Lower::Rsqrt { fs, fsf, ft, ftf } => {
            [(fs, fbit(fsf)), (ft, fbit(ftf))]
        }
        Lower::Sqrt { ft, ftf } => [(ft, fbit(ftf)), (0, 0)],
        Lower::Mtir { fs, fsf, .. } | Lower::Rinit { fs, fsf } | Lower::Rxor { fs, fsf } => {
            [(fs, fbit(fsf)), (0, 0)]
        }
        Lower::Efu { op, fs, fsf } => [(fs, op.src_mask(fbit(fsf))), (0, 0)],
        _ => [(0, 0); 2],
    }
}
