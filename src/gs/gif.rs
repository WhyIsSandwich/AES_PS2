//! GIF packet parser (EE User's Manual, GIF chapter): GIFtags and their
//! PACKED / REGLIST / IMAGE data, one parser state per path (PATH1-3).
//! Arbitration between the paths is the caller's job: [`GifEvent`] says
//! whether a path is inside a packet or has just ended one with EOP.

use super::Gs;
use super::regs::*;
use aruan_snap::{Reader, Writer};

pub const FLG_PACKED: u32 = 0;
pub const FLG_REGLIST: u32 = 1;
pub const FLG_IMAGE: u32 = 2;

/// PACKED register descriptors with their own format.
pub const DESC_PRIM: u32 = 0x0;
pub const DESC_RGBA: u32 = 0x1;
pub const DESC_STQ: u32 = 0x2;
pub const DESC_UV: u32 = 0x3;
pub const DESC_XYZF2: u32 = 0x4;
pub const DESC_XYZ2: u32 = 0x5;
pub const DESC_FOG: u32 = 0xA;
pub const DESC_AD: u32 = 0xE;
pub const DESC_NOP: u32 = 0xF;

/// What a quadword did to its path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GifEvent {
    /// The current tag expects more data.
    InTag,
    /// A tag without EOP is complete: the next quadword is a new tag of
    /// the same packet.
    TagEnd,
    /// A tag with EOP is complete: the packet is over, the path may be
    /// released.
    PacketEnd,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PathState {
    /// Inside a tag's data.
    active: bool,
    /// A tag of the current packet has been read and EOP not yet seen.
    in_packet: bool,
    eop: bool,
    flg: u32,
    nreg: u32,
    regs: u64,
    /// Data units left: quadwords (PACKED, IMAGE) or registers (REGLIST).
    left: u32,
    /// Next descriptor index.
    reg: u32,
    /// Q kept from the last ST descriptor.
    q: u32,
}

/// The GIF's three path parsers.
pub struct Gif {
    paths: [PathState; 3],
}

impl Default for Gif {
    fn default() -> Self {
        Self::new()
    }
}

/// assumption: the PACKED Q register is set to 1.0 when a GIFtag is read.
const Q_AT_TAG: u32 = 0x3F80_0000;

impl Gif {
    pub fn new() -> Gif {
        Gif {
            paths: [PathState::default(); 3],
        }
    }

    pub fn reset(&mut self) {
        *self = Gif::new();
    }

    /// True while `path` is inside a packet (a tag read, EOP not yet
    /// completed).
    pub fn in_packet(&self, path: usize) -> bool {
        self.paths[path].in_packet
    }

    /// Feeds one quadword of `path` (0..=2 for PATH1..PATH3).
    pub fn qword(&mut self, path: usize, q: [u32; 4], gs: &mut Gs) -> GifEvent {
        let p = &mut self.paths[path];
        let lo = q[0] as u64 | (q[1] as u64) << 32;
        let hi = q[2] as u64 | (q[3] as u64) << 32;
        if !p.active {
            let nloop = bits(lo, 0, 15);
            let eop = lo >> 15 & 1 != 0;
            let pre = lo >> 46 & 1 != 0;
            let prim = bits(lo, 47, 11);
            // assumption: FLG 3 (disabled) behaves like IMAGE.
            let flg = bits(lo, 58, 2).min(FLG_IMAGE);
            let nreg = match bits(lo, 60, 4) {
                0 => 16,
                n => n,
            };
            *p = PathState {
                active: false,
                in_packet: true,
                eop,
                flg,
                nreg,
                regs: hi,
                left: match flg {
                    FLG_IMAGE => nloop,
                    _ => nloop * nreg,
                },
                reg: 0,
                q: Q_AT_TAG,
            };
            // assumption: PRE only takes effect in PACKED mode.
            if pre && flg == FLG_PACKED {
                gs.write_reg(PRIM, prim as u64);
            }
            if p.left == 0 {
                return Self::finish(p);
            }
            p.active = true;
            return GifEvent::InTag;
        }
        match p.flg {
            FLG_PACKED => {
                let d = (p.regs >> (p.reg * 4)) as u32 & 15;
                Self::packed(p, d, q, lo, hi, gs);
                p.reg += 1;
                if p.reg == p.nreg { p.reg = 0; }
                p.left -= 1;
            }
            FLG_REGLIST => {
                for data in [lo, hi] {
                    if p.left == 0 {
                        // Odd register count: the upper half is padding.
                        break;
                    }
                    let d = (p.regs >> (p.reg * 4)) as u32 & 15;
                    // assumption: A+D and NOP descriptors write nothing in
                    // REGLIST mode.
                    if d != DESC_AD && d != DESC_NOP {
                        gs.write_reg(d as u8, data);
                    }
                    p.reg += 1;
                    if p.reg == p.nreg { p.reg = 0; }
                    p.left -= 1;
                }
            }
            _ => {
                gs.write_hwreg(lo);
                gs.write_hwreg(hi);
                p.left -= 1;
            }
        }
        if p.left == 0 {
            Self::finish(p)
        } else {
            GifEvent::InTag
        }
    }

    fn finish(p: &mut PathState) -> GifEvent {
        p.active = false;
        if p.eop {
            p.in_packet = false;
            GifEvent::PacketEnd
        } else {
            GifEvent::TagEnd
        }
    }

    /// Batch complete STQ, [NOP], RGBA, XYZ records on PATH1. There are no
    /// context writes, SIGNALs or arbitration points inside this run.
    /// Leave partial records and every other layout to qword().
    pub(crate) fn vertices(&mut self, data: &[[u32;4]], gs: &mut Gs) -> Option<(usize,GifEvent)> {
        let p = &mut self.paths[0];
        if !p.active || p.flg != FLG_PACKED || p.reg != 0 { return None; }
        match (p.nreg,p.regs & 0xffff) {
            (3,d) if matches!(d & 0xfff,0x412 | 0x512) => Self::stq::<3>(p,data,gs),
            (4,0x41f2 | 0x51f2) => Self::stq::<4>(p,data,gs),
            _ => None,
        }
    }

    fn stq<const N:usize>(p:&mut PathState,data:&[[u32;4]],gs:&mut Gs) -> Option<(usize,GifEvent)> {
        let count = data.len().min(p.left as usize) / N * N;
        if count < 3*N { return None; }
        let ctx = super::DrawCtx::from_regs(&gs.regs, gs.attr());
        let fog = (p.regs >> (4*(N-1))) & 15 == 4;
        for v in data[..count].chunks_exact(N) {
            let [s,t,q,_] = v[0];
            p.q = q;
            let [r,g,b,a] = v[N-2];
            let rgba = u32::from_le_bytes([r as u8,g as u8,b as u8,a as u8]);
            let [x,y,z,w] = v[N-1];
            let xy = (x & 65535) as u64 | ((y & 65535) as u64) << 16;
            let draw = w & 0x8000 == 0;
            let (reg, xyz) = if fog {
                (if draw { XYZF2 } else { XYZF3 },
                 xy | (((z >> 4) & 0xffffff) as u64) << 32 | ((w >> 4) as u64) << 56)
            } else {
                (if draw { XYZ2 } else { XYZ3 }, xy | (z as u64) << 32)
            };
            for (addr, word) in [(ST,s as u64 | (t as u64)<<32),
                                 (RGBAQ,rgba as u64 | (q as u64)<<32), (reg,xyz)] {
                gs.log(addr,word);
                gs.regs[addr as usize] = word;
            }
            gs.vertex_with_context(reg,xyz,draw,Some(&ctx));
        }
        p.left -= count as u32;
        Some((count, if p.left == 0 { Self::finish(p) } else { GifEvent::InTag }))
    }

    /// One PACKED quadword for descriptor `d`.
    fn packed(p: &mut PathState, d: u32, q: [u32; 4], lo: u64, hi: u64, gs: &mut Gs) {
        match d {
            DESC_PRIM => gs.write_reg(PRIM, lo & 0x7FF),
            DESC_RGBA => {
                let c =
                    (q[0] & 0xFF) | (q[1] & 0xFF) << 8 | (q[2] & 0xFF) << 16 | (q[3] & 0xFF) << 24;
                gs.write_reg(RGBAQ, c as u64 | (p.q as u64) << 32);
            }
            DESC_STQ => {
                gs.write_reg(ST, lo);
                p.q = q[2];
            }
            DESC_UV => gs.write_reg(UV, (q[0] & 0x3FFF) as u64 | ((q[1] & 0x3FFF) as u64) << 16),
            DESC_XYZF2 => {
                let xy = (q[0] & 0xFFFF) as u64 | ((q[1] & 0xFFFF) as u64) << 16;
                let z = ((q[2] >> 4) & 0xFF_FFFF) as u64;
                let f = ((q[3] >> 4) & 0xFF) as u64;
                let adc = q[3] >> 15 & 1 != 0;
                gs.write_reg(if adc { XYZF3 } else { XYZF2 }, xy | z << 32 | f << 56);
            }
            DESC_XYZ2 => {
                let xy = (q[0] & 0xFFFF) as u64 | ((q[1] & 0xFFFF) as u64) << 16;
                let adc = q[3] >> 15 & 1 != 0;
                gs.write_reg(if adc { XYZ3 } else { XYZ2 }, xy | (q[2] as u64) << 32);
            }
            DESC_FOG => gs.write_reg(FOG, (((q[3] >> 4) & 0xFF) as u64) << 56),
            DESC_AD => gs.write_reg(hi as u8, lo),
            DESC_NOP => {}
            // TEX0_1/2, CLAMP_1/2, XYZF3, XYZ3 and the rest: the low 64 bits
            // go to the register at the descriptor's address.
            _ => gs.write_reg(d as u8, lo),
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u32(0x4649_4741); // "AGIF"
        for p in self.paths.iter() {
            w.bool(p.active);
            w.bool(p.in_packet);
            w.bool(p.eop);
            w.u32(p.flg);
            w.u32(p.nreg);
            w.u64(p.regs);
            w.u32(p.left);
            w.u32(p.reg);
            w.u32(p.q);
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        if r.u32()? != 0x4649_4741 {
            return Err("gif: not a GIF state".into());
        }
        for p in self.paths.iter_mut() {
            p.active = r.bool()?;
            p.in_packet = r.bool()?;
            p.eop = r.bool()?;
            p.flg = r.u32()?;
            p.nreg = r.u32()?;
            p.regs = r.u64()?;
            p.left = r.u32()?;
            p.reg = r.u32()?;
            p.q = r.u32()?;
            if p.nreg > 16 || p.flg > FLG_IMAGE || (p.active && (p.nreg == 0 || p.reg >= p.nreg)) {
                return Err("gif: bad path state".into());
            }
        }
        Ok(())
    }
}
