//! The reverb unit of one core: input resampled to half rate, the same-side
//! / different-side reflections, four comb taps, two all-pass stages, and
//! the output resampled back up. Integer arithmetic only.

use super::mem::{ADDR_MASK, SoundMem};
use super::tables::REVERB_FIR;
use aruan_snap::{Reader, Writer};

const TAPS: usize = 39;

/// Register slots of the 22 reverb address registers, in register order
/// (0x2E4 + 4 * slot).
pub(super) mod slot {
    pub const APF1_DISP: usize = 0; // FB_SRC_A
    pub const APF2_DISP: usize = 1; // FB_SRC_B
    pub const SAME_L_DST: usize = 2; // IIR_DEST_A0
    pub const SAME_R_DST: usize = 3; // IIR_DEST_A1
    pub const COMB1_L: usize = 4; // ACC_SRC_A0
    pub const COMB1_R: usize = 5;
    pub const COMB2_L: usize = 6; // ACC_SRC_B0
    pub const COMB2_R: usize = 7;
    pub const SAME_L_SRC: usize = 8; // IIR_SRC_A0
    pub const SAME_R_SRC: usize = 9; // IIR_SRC_A1
    pub const DIFF_L_DST: usize = 10; // IIR_DEST_B0
    pub const DIFF_R_DST: usize = 11; // IIR_DEST_B1
    pub const COMB3_L: usize = 12; // ACC_SRC_C0
    pub const COMB3_R: usize = 13;
    pub const COMB4_L: usize = 14; // ACC_SRC_D0
    pub const COMB4_R: usize = 15;
    /// IIR_SRC_B1 (0x324): read from the left, feeds the right destination.
    pub const DIFF_L_SRC: usize = 16;
    /// IIR_SRC_B0 (0x328): read from the right, feeds the left destination.
    pub const DIFF_R_SRC: usize = 17;
    pub const APF1_L: usize = 18; // MIX_DEST_A0
    pub const APF1_R: usize = 19;
    pub const APF2_L: usize = 20; // MIX_DEST_B0
    pub const APF2_R: usize = 21;
}

/// Volume slots (0x774 + 2 * slot in the core's volume block).
pub(super) mod vol {
    pub const IIR: usize = 0; // IIR_ALPHA
    pub const COMB1: usize = 1; // ACC_COEF_A..D
    pub const WALL: usize = 5; // IIR_COEF
    pub const APF1: usize = 6; // FB_ALPHA
    pub const APF2: usize = 7; // FB_X
    pub const IN_L: usize = 8;
    pub const IN_R: usize = 9;
}

/// The register values the unit runs from (read from the core's registers
/// every tick).
pub(super) struct ReverbRegs {
    /// Work area start / end (inclusive), word addresses.
    pub esa: u32,
    pub eea: u32,
    pub addr: [u32; 22],
    pub vol: [i32; 10],
}

#[derive(Clone)]
pub(super) struct Reverb {
    /// Current buffer address (word).
    pub pos: u32,
    in_hist: [[i32; TAPS]; 2],
    out_hist: [[i32; TAPS]; 2],
    head: usize,
    /// Half-rate phase: the unit runs on every other output tick.
    odd: bool,
}

#[inline]
fn sat(v: i64) -> i32 {
    v.clamp(-0x8000, 0x7FFF) as i32
}

#[inline]
fn mul(a: i64, b: i64) -> i64 {
    (a * b) >> 15
}

impl Reverb {
    pub fn new() -> Self {
        Reverb {
            pos: 0,
            in_hist: [[0; TAPS]; 2],
            out_hist: [[0; TAPS]; 2],
            head: 0,
            odd: false,
        }
    }

    fn fir(hist: &[i32; TAPS], head: usize) -> i64 {
        // Half-band: besides the middle tap only the even ones count, and
        // they mirror each other.
        const MIDDLE: usize = TAPS / 2;
        const {
            let mut k = 0;
            while k < TAPS {
                assert!(REVERB_FIR[k] == REVERB_FIR[TAPS - 1 - k]);
                assert!(k % 2 == 0 || k == MIDDLE || REVERB_FIR[k] == 0);
                k += 1;
            }
        }
        let at = |k: usize| {
            let i = head + k;
            hist[if i < TAPS { i } else { i - TAPS }] as i64
        };
        (0..MIDDLE).step_by(2).fold(REVERB_FIR[MIDDLE] as i64 * at(MIDDLE), |acc, k| {
            acc + REVERB_FIR[k] as i64 * (at(k) + at(TAPS - 1 - k))
        })
    }

    /// One output-rate tick. `wet` is the core's reverb input (L, R);
    /// `write` is ATTR's effect enable (off = the buffer is only read).
    /// Returns the reverb output before the effect volume.
    pub fn tick(
        &mut self,
        wet: [i32; 2],
        regs: &ReverbRegs,
        write: bool,
        mem: &mut SoundMem,
    ) -> [i32; 2] {
        // Newest sample goes to `head`, which then moves back one slot, so
        // hist[(head + k) % TAPS] is k samples old after the move.
        let slot_new = self.head;
        self.in_hist[0][slot_new] = wet[0];
        self.in_hist[1][slot_new] = wet[1];
        self.odd = !self.odd;
        let produced = if self.odd {
            let lin = sat(Self::fir(&self.in_hist[0], slot_new) >> 15);
            let rin = sat(Self::fir(&self.in_hist[1], slot_new) >> 15);
            self.half_rate(lin, rin, regs, write, mem)
        } else {
            [0, 0]
        };
        self.out_hist[0][slot_new] = produced[0];
        self.out_hist[1][slot_new] = produced[1];
        // Zero-stuffed back to the output rate: twice the filter gain.
        let out = [
            sat(Self::fir(&self.out_hist[0], slot_new) >> 14),
            sat(Self::fir(&self.out_hist[1], slot_new) >> 14),
        ];
        self.head = (self.head + TAPS - 1) % TAPS;
        out
    }

    /// The buffer address `off` words from the current one, wrapped in the
    /// work area.
    fn at(&self, regs: &ReverbRegs, off: i64) -> u32 {
        let size = regs.eea as i64 - regs.esa as i64 + 1;
        if size <= 0 {
            return regs.esa;
        }
        let rel = (self.pos as i64 - regs.esa as i64 + off).rem_euclid(size);
        (regs.esa as i64 + rel) as u32 & ADDR_MASK
    }

    fn rd(&self, regs: &ReverbRegs, mem: &SoundMem, off: i64) -> i64 {
        mem.ram[self.at(regs, off) as usize] as i16 as i64
    }

    fn wr(&self, regs: &ReverbRegs, mem: &mut SoundMem, off: i64, v: i32) {
        let a = self.at(regs, off);
        mem.write(a, v as i16 as u16);
    }

    /// One half-rate step of the published reverb formula (left and right
    /// together; see Assumptions).
    fn half_rate(
        &mut self,
        lin: i32,
        rin: i32,
        regs: &ReverbRegs,
        write: bool,
        mem: &mut SoundMem,
    ) -> [i32; 2] {
        use slot::*;
        let a = |s: usize| regs.addr[s] as i64;
        let v = |s: usize| regs.vol[s] as i64;
        let lin = mul(v(vol::IN_L), lin as i64);
        let rin = mul(v(vol::IN_R), rin as i64);

        if write {
            // Same side, then different side reflections.
            let refl = |input: i64, dst: usize, src: usize, me: &Self, mem: &SoundMem| {
                let prev = me.rd(regs, mem, a(dst) - 1);
                let x = input + mul(me.rd(regs, mem, a(src)), v(vol::WALL)) - prev;
                sat(mul(x, v(vol::IIR)) + prev)
            };
            let sl = refl(lin, SAME_L_DST, SAME_L_SRC, self, mem);
            let sr = refl(rin, SAME_R_DST, SAME_R_SRC, self, mem);
            let dl = refl(lin, DIFF_L_DST, DIFF_R_SRC, self, mem);
            let dr = refl(rin, DIFF_R_DST, DIFF_L_SRC, self, mem);
            self.wr(regs, mem, a(SAME_L_DST), sl);
            self.wr(regs, mem, a(SAME_R_DST), sr);
            self.wr(regs, mem, a(DIFF_L_DST), dl);
            self.wr(regs, mem, a(DIFF_R_DST), dr);
        }

        let comb = |taps: [usize; 4], me: &Self, mem: &SoundMem| {
            let mut acc = 0i64;
            for (i, t) in taps.into_iter().enumerate() {
                acc += v(vol::COMB1 + i) * me.rd(regs, mem, a(t));
            }
            sat(acc >> 15) as i64
        };
        let mut l = comb([COMB1_L, COMB2_L, COMB3_L, COMB4_L], self, mem);
        let mut r = comb([COMB1_R, COMB2_R, COMB3_R, COMB4_R], self, mem);

        for (disp, dl, dr, g) in [
            (APF1_DISP, APF1_L, APF1_R, vol::APF1),
            (APF2_DISP, APF2_L, APF2_R, vol::APF2),
        ] {
            let d = a(disp);
            let dly_l = self.rd(regs, mem, a(dl) - d);
            let dly_r = self.rd(regs, mem, a(dr) - d);
            let wl = sat(l - mul(v(g), dly_l)) as i64;
            let wr = sat(r - mul(v(g), dly_r)) as i64;
            if write {
                self.wr(regs, mem, a(dl), wl as i32);
                self.wr(regs, mem, a(dr), wr as i32);
            }
            l = sat(mul(wl, v(g)) + dly_l) as i64;
            r = sat(mul(wr, v(g)) + dly_r) as i64;
        }

        // Next buffer address, wrapping inside the work area.
        self.pos = if self.pos >= regs.eea || self.pos < regs.esa {
            regs.esa
        } else {
            self.pos + 1
        };
        [l as i32, r as i32]
    }

    pub fn save(&self, w: &mut Writer) {
        w.u32(self.pos);
        for h in self.in_hist.iter().chain(self.out_hist.iter()) {
            w.i32s(h);
        }
        w.u32(self.head as u32);
        w.bool(self.odd);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        let e = |x: String| format!("spu2 reverb: {x}");
        self.pos = r.u32().map_err(e)? & ADDR_MASK;
        for h in self.in_hist.iter_mut().chain(self.out_hist.iter_mut()) {
            let v = r.i32s().map_err(e)?;
            if v.len() != TAPS {
                return Err("spu2 reverb: bad history".into());
            }
            h.copy_from_slice(&v);
        }
        let head = r.u32().map_err(e)? as usize;
        if head >= TAPS {
            return Err("spu2 reverb: bad history index".into());
        }
        self.head = head;
        self.odd = r.bool().map_err(e)?;
        Ok(())
    }
}

/// The filter against its definition, wherever the history begins.
#[test]
fn the_folded_filter_matches_every_tap() {
    let mut x = 0x2545_F491u32;
    let mut hist = [0; TAPS];
    for round in 0..200 {
        for h in &mut hist {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *h = if round % 2 == 0 { x as i32 } else { x as i16 as i32 };
        }
        for head in 0..TAPS {
            let want: i64 = (0..TAPS).map(|k| REVERB_FIR[k] as i64 * hist[(head + k) % TAPS] as i64).sum();
            assert_eq!(Reverb::fir(&hist, head), want);
        }
    }
}
