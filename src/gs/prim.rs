//! Vertex queue and primitive records.
//!
//! A vertex kick turns the queue into a self-contained [`Prim`]: the
//! vertices in window coordinates plus a plain-data snapshot of every
//! register that affects drawing ([`DrawCtx`]). The rasterizer is a pure
//! function of (record, CLUT buffer, local memory), so another backend
//! can consume the same records.

use super::Gs;
use super::regs::*;
use super::tex;

/// One vertex, X/Y already in window coordinates (12.4 fixed point,
/// XYOFFSET subtracted).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vertex {
    pub x: i32,
    pub y: i32,
    pub z: u32,
    pub f: u8,
    pub rgba: [u8; 4],
    pub s: f32,
    pub t: f32,
    pub q: f32,
    /// U / V in 10.4 fixed point.
    pub u: u32,
    pub v: u32,
}

/// Every register value drawing depends on, decoded.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DrawCtx {
    pub attr: PrimAttr,
    pub tex0: Tex0,
    pub clamp: Clamp,
    pub tex1: Tex1,
    /// (TBP, TBW) of mipmap levels 0..=6.
    pub mip: [(u32, u32); 7],
    pub scissor: Scissor,
    pub alpha: Alpha,
    pub test: Test,
    pub fba: bool,
    pub frame: Frame,
    pub zbuf: Zbuf,
    pub texa: Texa,
    /// FOGCOL as a packed colour (R 7:0, G 15:8, B 23:16).
    pub fogcol: u32,
    pub dimx: [[i32; 4]; 4],
    pub dthe: bool,
    pub colclamp: bool,
    pub pabe: bool,
    pub scanmsk: u32,
}

/// A primitive ready to rasterize.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prim {
    /// PRIM type (`PRIM_POINT` ..= `PRIM_SPRITE`).
    pub kind: u32,
    /// Vertices in kick order; the last one used is the provoking vertex
    /// (flat colour).
    pub v: [Vertex; 3],
    pub nv: usize,
    pub ctx: DrawCtx,
}

/// A short run of PATH1 triangle-strip kicks. Keep the two incoming
/// vertices and a bit for each drawing kick. ADC advances the strip
/// without emitting that triangle. No run depends on a previous event.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Strip {
    pub(super) vertices: [Vertex; 7],
    pub(super) draws: u8,
    attr: PrimAttr,
    regs: [u64; 19],
}

impl Strip {
    pub(super) fn addresses(c: u8) -> [u8; 19] {
        [TEX0_1+c, TEX1_1+c, MIPTBP1_1+c, MIPTBP2_1+c, CLAMP_1+c,
         SCISSOR_1+c, ALPHA_1+c, TEST_1+c, FBA_1+c, FRAME_1+c, ZBUF_1+c,
         XYOFFSET_1+c, TEXA, FOGCOL, DIMX, DTHE, COLCLAMP, PABE, SCANMSK]
    }

    pub(super) fn start(gs: &Gs) -> Self {
        let attr = gs.attr();
        let regs = Self::addresses(attr.ctxt as u8).map(|a| gs.regs[a as usize]);
        let mut strip = Self { attr, regs, ..Self::default() };
        strip.vertices[..gs.vq_len].copy_from_slice(&gs.vq[..gs.vq_len]);
        strip
    }

    /// The strip decoded for the renderer: the drawing context (from the
    /// 19-register snapshot, no full register image), the window-space
    /// vertices and the bit per drawing kick (bit `i` draws vertices
    /// `i-2..=i`).
    pub(super) fn expand(&self) -> (DrawCtx, [Vertex; 7], u8) {
        let ctx = DrawCtx::from_snapshot(self.attr, &self.regs);
        let off = XyOffset::from(self.regs[11]);
        let mut vertices = self.vertices;
        for v in &mut vertices {
            v.x -= off.ofx as i32;
            v.y -= off.ofy as i32;
        }
        (ctx, vertices, self.draws)
    }

    /// Expand on the renderer thread, using the same register decode
    /// and provoking vertex as individual kicks.
    pub fn for_each(&self, mut emit: impl FnMut(&Prim)) {
        let (ctx, vertices, mut draws) = self.expand();
        let mut p = Prim { kind: PRIM_TRIANGLE_STRIP, nv: 3, v: [Vertex::default(); 3], ctx };
        while draws != 0 {
            let end = draws.trailing_zeros() as usize;
            draws &= draws - 1;
            p.v.copy_from_slice(&vertices[end-2..=end]);
            emit(&p);
        }
    }
}

impl DrawCtx {
    /// Snapshot of the registers selected by `attr.ctxt`.
    pub fn from_regs(r: &[u64; NREGS], attr: PrimAttr) -> Self {
        let c = attr.ctxt as usize;
        let tex0 = Tex0::from(r[TEX0_1 as usize + c]);
        let tex1 = Tex1::from(r[TEX1_1 as usize + c]);
        let m1 = Miptbp::from(r[MIPTBP1_1 as usize + c]);
        let m2 = Miptbp::from(r[MIPTBP2_1 as usize + c]);
        Self {
            attr,
            tex0,
            clamp: Clamp::from(r[CLAMP_1 as usize + c]),
            tex1,
            mip: tex::mip_bases(&tex0, &tex1, &m1, &m2),
            scissor: Scissor::from(r[SCISSOR_1 as usize + c]),
            alpha: Alpha::from(r[ALPHA_1 as usize + c]),
            test: Test::from(r[TEST_1 as usize + c]),
            fba: r[FBA_1 as usize + c] & 1 != 0,
            frame: Frame::from(r[FRAME_1 as usize + c]),
            zbuf: Zbuf::from(r[ZBUF_1 as usize + c]),
            texa: Texa::from(r[TEXA as usize]),
            fogcol: r[FOGCOL as usize] as u32 & 0xFF_FFFF,
            dimx: dimx(r[DIMX as usize]),
            dthe: r[DTHE as usize] & 1 != 0,
            colclamp: r[COLCLAMP as usize] & 1 != 0,
            pabe: r[PABE as usize] & 1 != 0,
            scanmsk: r[SCANMSK as usize] as u32 & 3,
        }
    }

    /// Snapshot from the 19 registers a [`Strip`] carries (the addresses
    /// `Strip::start` reads, in that order): the same decode as
    /// [`DrawCtx::from_regs`] without building a register image.
    fn from_snapshot(attr: PrimAttr, r: &[u64; 19]) -> Self {
        let tex0 = Tex0::from(r[0]);
        let tex1 = Tex1::from(r[1]);
        let m1 = Miptbp::from(r[2]);
        let m2 = Miptbp::from(r[3]);
        Self {
            attr,
            tex0,
            clamp: Clamp::from(r[4]),
            tex1,
            mip: tex::mip_bases(&tex0, &tex1, &m1, &m2),
            scissor: Scissor::from(r[5]),
            alpha: Alpha::from(r[6]),
            test: Test::from(r[7]),
            fba: r[8] & 1 != 0,
            frame: Frame::from(r[9]),
            zbuf: Zbuf::from(r[10]),
            texa: Texa::from(r[12]),
            fogcol: r[13] as u32 & 0xFF_FFFF,
            dimx: dimx(r[14]),
            dthe: r[15] & 1 != 0,
            colclamp: r[16] & 1 != 0,
            pabe: r[17] & 1 != 0,
            scanmsk: r[18] as u32 & 3,
        }
    }
}

/// Vertices a primitive type needs before it draws.
pub fn vertices_needed(kind: u32) -> usize {
    match kind {
        PRIM_POINT => 1,
        PRIM_LINE | PRIM_LINE_STRIP | PRIM_SPRITE => 2,
        PRIM_TRIANGLE | PRIM_TRIANGLE_STRIP | PRIM_TRIANGLE_FAN => 3,
        _ => 1,
    }
}

impl Gs {
    /// Drawing attributes in effect (PRMODECONT selects PRIM or PRMODE).
    pub fn attr(&self) -> PrimAttr {
        if self.regs[PRMODECONT as usize] & 1 != 0 {
            PrimAttr::from(self.regs[PRIM as usize])
        } else {
            PrimAttr::from(self.regs[PRMODE as usize])
        }
    }

    /// Queues a vertex from the current RGBAQ / ST / UV / FOG and the
    /// written XYZ register; `draw` is false for XYZ3 / XYZF3.
    pub(crate) fn vertex_kick(&mut self, reg: u8, data: u64, draw: bool) {
        self.vertex_with_context(reg, data, draw, None);
    }

    pub(super) fn vertex_with_context(&mut self, reg: u8, data: u64, draw: bool, ctx: Option<&DrawCtx>) {
        let with_f = matches!(reg, XYZF2 | XYZF3);
        let rgbaq = self.regs[RGBAQ as usize];
        let st = self.regs[ST as usize];
        let uv = self.regs[UV as usize];
        let v = Vertex {
            x: bits(data, 0, 16) as i32,
            y: bits(data, 16, 16) as i32,
            z: if with_f {
                bits(data, 32, 24)
            } else {
                (data >> 32) as u32
            },
            f: if with_f {
                bits(data, 56, 8) as u8
            } else {
                bits(self.regs[FOG as usize], 56, 8) as u8
            },
            rgba: (rgbaq as u32).to_le_bytes(),
            s: f32::from_bits(st as u32),
            t: f32::from_bits((st >> 32) as u32),
            q: f32::from_bits((rgbaq >> 32) as u32),
            u: bits(uv, 0, 14),
            v: bits(uv, 16, 14),
        };
        let kind = bits(self.regs[PRIM as usize], 0, 3);
        if kind == 7 {
            self.vq_len = 0;
            return;
        }
        self.vq[self.vq_len] = v;
        self.vq_len += 1;
        if self.vq_len < vertices_needed(kind) {
            return;
        }
        let n = self.vq_len;
        if draw {
            let ctx = ctx.copied().unwrap_or_else(|| DrawCtx::from_regs(&self.regs, self.attr()));
            let off = XyOffset::from(self.regs[XYOFFSET_1 as usize + ctx.attr.ctxt as usize]);
            let mut pv = self.vq;
            for p in pv.iter_mut().take(n) {
                p.x -= off.ofx as i32;
                p.y -= off.ofy as i32;
            }
            let prim = Prim {
                kind,
                v: pv,
                nv: n,
                ctx,
            };
            if self.local_draw {
                super::raster::draw(&prim, &self.clut, &mut self.mem);
            }
            if let Some(log) = self.prim_log.as_mut() {
                log.push(prim);
            }
            if let Some(ev) = self.events.as_mut() {
                ev.push(super::GsEvent::Prim(prim));
            }
        }
        match kind {
            PRIM_LINE_STRIP => {
                self.vq[0] = self.vq[1];
                self.vq_len = 1;
            }
            PRIM_TRIANGLE_STRIP => {
                self.vq[0] = self.vq[1];
                self.vq[1] = self.vq[2];
                self.vq_len = 2;
            }
            PRIM_TRIANGLE_FAN => {
                self.vq[1] = self.vq[2];
                self.vq_len = 2;
            }
            _ => self.vq_len = 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gs::Gs;

    #[test]
    fn strip_expand_matches_the_register_image_decode() {
        for ctxt in [0u8, 1] {
            let mut gs = Gs::new();
            gs.write_reg(
                PRIM,
                PRIM_TRIANGLE_STRIP as u64 | 1 << 3 | 1 << 4 | 1 << 5 | (ctxt as u64) << 9,
            );
            // Distinct values in every register the strip snapshots, so a
            // swapped slot shows up in the decoded context.
            gs.write_reg(
                TEX0_1 + ctxt,
                400 * 32 | 4 << 14 | 7 << 20 | 6 << 26 | 6 << 30 | 1 << 34 | 2 << 35
                    | 100 << 37 | 1 << 51 | 1 << 55 | 3 << 56 | 4 << 61,
            );
            gs.write_reg(TEX1_1 + ctxt, 1 << 2 | 1 << 5 | 4 << 6 | 1 << 9 | 2 << 19 | 0xFFB << 32);
            gs.write_reg(MIPTBP1_1 + ctxt, 10 | 1 << 14 | 20 << 20 | 2 << 34 | 30 << 40 | 3 << 54);
            gs.write_reg(MIPTBP2_1 + ctxt, 40 | 4 << 14 | 50 << 20 | 5 << 34 | 60 << 40 | 6 << 54);
            gs.write_reg(CLAMP_1 + ctxt, 2 | 3 << 2 | 5 << 4 | 100 << 14 | 7 << 24 | 200 << 34);
            gs.write_reg(SCISSOR_1 + ctxt, 10 | 600 << 16 | 5 << 32 | 400 << 48);
            gs.write_reg(ALPHA_1 + ctxt, 1 | 2 << 2 | 3 << 4 | 1 << 6 | 0x80 << 32);
            gs.write_reg(TEST_1 + ctxt, 1 | 3 << 1 | 0x40 << 4 | 2 << 12 | 1 << 14 | 1 << 16 | 2 << 17);
            gs.write_reg(FBA_1 + ctxt, 1);
            gs.write_reg(FRAME_1 + ctxt, 20 | 10 << 16 | 1 << 24 | 0xFF << 32);
            gs.write_reg(ZBUF_1 + ctxt, 150 | 1 << 24 | 1 << 32);
            gs.write_reg(XYOFFSET_1 + ctxt, 0x1234 | 0x5678 << 32);
            gs.write_reg(TEXA, 0x20 | 1 << 15 | 0x40 << 32);
            gs.write_reg(FOGCOL, 0x12_3456);
            gs.write_reg(DIMX, 0x7654_3210 | 0xFEDC_BA98 << 32);
            gs.write_reg(DTHE, 1);
            gs.write_reg(COLCLAMP, 1);
            gs.write_reg(PABE, 1);
            gs.write_reg(SCANMSK, 3);
            let base = Vertex {
                x: 0x100,
                y: -0x80,
                z: 7,
                f: 9,
                rgba: [1, 2, 3, 4],
                s: 0.5,
                t: 0.25,
                q: 2.0,
                u: 16,
                v: 32,
            };
            gs.vq = [base, Vertex { x: 0x200, y: 0x40, ..base }, Vertex { x: 0x300, y: 0x180, ..base }];
            gs.vq_len = 3;
            let mut strip = Strip::start(&gs);
            for (i, v) in strip.vertices.iter_mut().enumerate().skip(3) {
                *v = Vertex { x: 0x400 + 16 * i as i32, y: 0x500 - 16 * i as i32, z: i as u32, ..base };
            }
            strip.draws = 0b111_1100;
            let (ctx, vertices, draws) = strip.expand();
            let mut image = [0u64; NREGS];
            for (addr, value) in Strip::addresses(ctxt).into_iter().zip(strip.regs) {
                image[addr as usize] = value;
            }
            assert_eq!(ctx, DrawCtx::from_regs(&image, gs.attr()));
            let off = XyOffset::from(gs.regs[XYOFFSET_1 as usize + ctxt as usize]);
            for (i, v) in vertices.iter().enumerate() {
                let want = &strip.vertices[i];
                assert_eq!(
                    (v.x, v.y),
                    (want.x - off.ofx as i32, want.y - off.ofy as i32),
                    "vertex {i}"
                );
                assert_eq!((v.z, v.f, v.rgba, v.s, v.t, v.q, v.u, v.v),
                           (want.z, want.f, want.rgba, want.s, want.t, want.q, want.u, want.v));
            }
            assert_eq!(draws, strip.draws);
            // for_each emits exactly the drawing kicks from the same context.
            let mut emitted = Vec::new();
            strip.for_each(|p| emitted.push(*p));
            let mut d = strip.draws;
            let mut n = 0;
            while d != 0 {
                let end = d.trailing_zeros() as usize;
                d &= d - 1;
                let p = &emitted[n];
                assert_eq!((p.kind, p.nv), (PRIM_TRIANGLE_STRIP, 3));
                assert_eq!(p.ctx, ctx);
                assert_eq!(&p.v[..], &vertices[end - 2..=end]);
                n += 1;
            }
            assert_eq!(n, 5);
            assert_eq!(n, emitted.len());
        }
    }
}
