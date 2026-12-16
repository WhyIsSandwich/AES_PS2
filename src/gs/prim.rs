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
