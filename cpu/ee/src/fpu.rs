//! COP1: the single-precision FPU.
//!
//! Arithmetic reuses `aruanps2_vu::float` (PS2 format: no denormals / NaN
//! / infinity, round toward zero, clamping with O / U, DIV / SQRT / RSQRT
//! with D / I); everything is integer arithmetic, so results never depend
//! on the host's float environment. EE-specific parts live here: the ACC
//! forms, C.cond, CVT.W.S / CVT.S.W, FCR31's flags and sticky flags.
//!
//! Flag rules (FCR31). Assumption, following the EE Core manual's split:
//! ADD / SUB / MUL / MADD / MSUB and their ACC forms write O and U from
//! their own result (set or cleared) and OR them into SO / SU; DIV / SQRT
//! / RSQRT write I and D the same way and OR them into SI / SD. Each class
//! leaves the other class's flags alone. ABS / NEG / MOV / MAX / MIN /
//! CVT / C.cond touch no flag except C.

use crate::{Ee, Inst, Op};
use aruanps2_vu::float::{self, FRes, MAX, SIGN};

/// FCR31 bits.
pub mod fcr {
    pub const SU: u32 = 1 << 3;
    pub const SO: u32 = 1 << 4;
    pub const SD: u32 = 1 << 5;
    pub const SI: u32 = 1 << 6;
    pub const U: u32 = 1 << 14;
    pub const O: u32 = 1 << 15;
    pub const D: u32 = 1 << 16;
    pub const I: u32 = 1 << 17;
    pub const C: u32 = 1 << 23;
    /// Bits CTC1 can write.
    pub const WRITABLE: u32 = SU | SO | SD | SI | U | O | D | I | C;
}

/// Assumption: FCR0 reads Implementation 0x2E, revision 0x30.
pub const FCR0_VALUE: u32 = 0x2E30;
/// Assumption: FCR31 after reset is 0.
pub const FCR31_RESET: u32 = 0;

/// Assumption (latencies, to be checked against the EE Core manual's
/// table): DIV.S and SQRT.S occupy the divider for 8 cycles, RSQRT.S for
/// 14; the other FPU operations are fully pipelined and cost one issue
/// cycle (their 4-cycle result latency is not modelled).
pub const FDIV_CYCLES: u64 = 8;
pub const FSQRT_CYCLES: u64 = 8;
pub const FRSQRT_CYCLES: u64 = 14;

/// C.cond comparison key: denormals read as zero, -0 == +0, otherwise
/// sign-magnitude order (exponent 255 is an ordinary number).
#[inline]
fn cmp_key(x: u32) -> i64 {
    if float::is_zero(x) {
        0
    } else {
        let m = (x & MAX) as i64;
        if x & SIGN != 0 { -m } else { m }
    }
}

impl Ee {
    #[inline]
    fn ou(&mut self, r: FRes) -> u32 {
        let f = &mut self.r.fcr31;
        *f &= !(fcr::O | fcr::U);
        if r.o {
            *f |= fcr::O | fcr::SO;
        }
        if r.u {
            *f |= fcr::U | fcr::SU;
        }
        r.v
    }

    #[inline]
    fn id(&mut self, d: float::Div) -> u32 {
        let f = &mut self.r.fcr31;
        *f &= !(fcr::I | fcr::D);
        if d.invalid {
            *f |= fcr::I | fcr::SI;
        }
        if d.div0 {
            *f |= fcr::D | fcr::SD;
        }
        d.v
    }

    /// Cycles to wait for the divider before an FPU instruction that
    /// touches registers `regs` or is itself a divide.
    fn fdiv_wait(&mut self, regs: &[u8], divide: bool, now: u64) -> u32 {
        if self.fdiv_ready > now && (divide || regs.contains(&self.fdiv_reg)) {
            let w = (self.fdiv_ready - now) as u32;
            self.fdiv_ready = 0;
            self.fdiv_reg = 32;
            w
        } else {
            0
        }
    }

    /// COP1 arithmetic (S / W formats). Returns cycles.
    pub(crate) fn fpu_op(&mut self, i: &Inst) -> u32 {
        self.fpu_issue(i, self.r.cycles)
    }

    /// Issue the last operation of a checked chain at its guest clock.
    /// The caller checks CU1 and retires the returned stall with the block.
    #[inline]
    pub fn native_divider(&mut self, word: u32, elapsed: u32) -> u32 {
        let i = crate::decode(word);
        debug_assert!(matches!(i.op, Op::DivS | Op::SqrtS | Op::RsqrtS));
        self.fpu_issue(&i, self.r.cycles + elapsed as u64) - 1
    }

    fn fpu_issue(&mut self, i: &Inst, now: u64) -> u32 {
        let (ft, fs, fd) = (i.rt as usize, i.rd as usize, i.sa as usize);
        let a = self.r.fpr[fs];
        let b = self.r.fpr[ft];
        let acc = self.r.acc;
        use Op::*;
        let divide = matches!(i.op, DivS | SqrtS | RsqrtS);
        let wait = self.fdiv_wait(&[fs as u8, ft as u8, fd as u8], divide, now);
        let mut lat = 0u64;
        match i.op {
            AddS => self.r.fpr[fd] = self.ou(float::add(a, b)),
            SubS => self.r.fpr[fd] = self.ou(float::sub(a, b)),
            MulS => self.r.fpr[fd] = self.ou(float::mul(a, b)),
            DivS => {
                self.r.fpr[fd] = self.id(float::div(a, b));
                lat = FDIV_CYCLES;
            }
            SqrtS => {
                self.r.fpr[fd] = self.id(float::sqrt(b));
                lat = FSQRT_CYCLES;
            }
            RsqrtS => {
                self.r.fpr[fd] = self.id(float::rsqrt(a, b));
                lat = FRSQRT_CYCLES;
            }
            AbsS => self.r.fpr[fd] = a & MAX,
            MovS => self.r.fpr[fd] = a,
            NegS => self.r.fpr[fd] = a ^ SIGN,
            AddaS => self.r.acc = self.ou(float::add(a, b)),
            SubaS => self.r.acc = self.ou(float::sub(a, b)),
            MulaS => self.r.acc = self.ou(float::mul(a, b)),
            MaddS => self.r.fpr[fd] = self.ou(float::madd(acc, a, b)),
            MsubS => self.r.fpr[fd] = self.ou(float::msub(acc, a, b)),
            MaddaS => self.r.acc = self.ou(float::madd(acc, a, b)),
            MsubaS => self.r.acc = self.ou(float::msub(acc, a, b)),
            // CVT.W.S: toward zero, saturating to 0x7FFF_FFFF / 0x8000_0000.
            CvtWS => self.r.fpr[fd] = float::ftoi(a, 0),
            // CVT.S.W: assumption: truncated like every other FPU result.
            CvtSW => self.r.fpr[fd] = float::itof(a, 0),
            MaxS => self.r.fpr[fd] = float::max(a, b),
            MinS => self.r.fpr[fd] = float::min(a, b),
            CF | CEq | CLt | CLe => {
                let (x, y) = (cmp_key(a), cmp_key(b));
                let c = match i.op {
                    CF => false,
                    CEq => x == y,
                    CLt => x < y,
                    _ => x <= y,
                };
                if c {
                    self.r.fcr31 |= fcr::C;
                } else {
                    self.r.fcr31 &= !fcr::C;
                }
            }
            _ => unreachable!(),
        }
        if lat != 0 {
            self.fdiv_ready = now + wait as u64 + lat;
            self.fdiv_reg = fd as u8;
        }
        1 + wait
    }

    /// Stall before MFC1 / SWC1 reading `r` while the divider writes it.
    pub(crate) fn fpu_read_wait(&mut self, r: u8) -> u32 {
        self.fdiv_wait(&[r], false, self.r.cycles)
    }

    /// CFC1: FCR0 or FCR31; assumption: other numbers read 0.
    pub(crate) fn cfc1(&self, n: usize) -> u32 {
        match n {
            0 => self.r.fcr0,
            31 => self.r.fcr31,
            _ => 0,
        }
    }

    /// CTC1: only FCR31's flag / condition bits are writable.
    pub(crate) fn ctc1(&mut self, n: usize, v: u32) {
        if n == 31 {
            self.r.fcr31 = v & fcr::WRITABLE;
        }
    }
}
