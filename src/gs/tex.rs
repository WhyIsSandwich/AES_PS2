//! Texture unit: CLUT buffer loading and lookup, TEXA alpha expansion,
//! texel fetch in every storage mode, wrap modes, nearest / bilinear
//! filtering, LOD and mipmap selection, and the texture function (TFX).
//!
//! Colours are packed like a PSMCT32 pixel: R bits 7:0, G 15:8,
//! B 23:16, A 31:24.

use super::prim::DrawCtx;
use super::regs::*;
use super::swizzle::read_pixel;

/// The on-chip CLUT buffer: 1 KiB as 512 halfwords. 16-bit entries take
/// one halfword; 32-bit entries keep their low half in 0..256 and their
/// high half in 256..512.
pub type ClutBuf = [u16; 512];

#[inline]
pub fn pack(r: u32, g: u32, b: u32, a: u32) -> u32 {
    (r & 0xFF) | (g & 0xFF) << 8 | (b & 0xFF) << 16 | (a & 0xFF) << 24
}

#[inline]
pub fn unpack(c: u32) -> [i32; 4] {
    [
        (c & 0xFF) as i32,
        (c >> 8 & 0xFF) as i32,
        (c >> 16 & 0xFF) as i32,
        (c >> 24) as i32,
    ]
}

/// RGBA5551 to 8 bits per channel: each 5-bit channel is shifted left by
/// 3 (low bits zero); alpha through TEXA.
/// assumption: AEM forces alpha 0 only for R=G=B=0 with the A bit clear
/// (an A bit of 1 always yields TA1).
pub fn expand16(v: u32, texa: &Texa) -> u32 {
    let (r, g, b) = ((v & 0x1F) << 3, (v >> 5 & 0x1F) << 3, (v >> 10 & 0x1F) << 3);
    let a = if v & 0x8000 != 0 {
        texa.ta1
    } else if texa.aem && v & 0x7FFF == 0 {
        0
    } else {
        texa.ta0
    };
    pack(r, g, b, a)
}

/// RGB24 with alpha TA0, or 0 for black when AEM is set.
pub fn expand24(v: u32, texa: &Texa) -> u32 {
    let a = if texa.aem && v & 0xFF_FFFF == 0 {
        0
    } else {
        texa.ta0
    };
    (v & 0xFF_FFFF) | a << 24
}

/// 32-bit colour to RGBA5551 (top 5 bits per channel, alpha bit 7).
#[inline]
pub fn to16(c: u32) -> u32 {
    (c >> 3 & 0x1F) | (c >> 11 & 0x1F) << 5 | (c >> 19 & 0x1F) << 10 | (c >> 31) << 15
}

/// CLUT position (x, y) of entry `i` in CSM1 storage: T8 uses a 16x16
/// area whose entry numbers swap bits 3 and 4, T4 an 8x2 area.
pub fn csm1_pos(i: u32, t8: bool) -> (u32, u32) {
    if t8 {
        let p = (i & 0xE7) | (i & 8) << 1 | (i & 0x10) >> 1;
        (p & 15, p >> 4)
    } else {
        (i & 7, i >> 3)
    }
}

#[inline]
fn clut_is32(cpsm: u32) -> bool {
    !matches!(cpsm, PSMCT16 | PSMCT16S)
}

/// Loads `count` CLUT entries (256 for T8, 16 for T4) from local memory
/// at CBP into the buffer at offset CSA * 16.
/// assumption: CSM1 reads with buffer width 1 (the 16x16 / 8x2 area fits
/// one page); CSM2 reads a single row at (COU * 16, COV) with TEXCLUT.CBW.
/// assumption: a CPSM other than CT16/CT16S loads as CT32.
pub fn load_clut(mem: &[u8], clut: &mut ClutBuf, t: &Tex0, texclut: &Texclut) {
    let t8 = matches!(t.psm, PSMT8 | PSMT8H);
    let count = if t8 { 256 } else { 16 };
    let cpsm = if clut_is32(t.cpsm) { PSMCT32 } else { t.cpsm };
    for i in 0..count {
        let v = if t.csm {
            read_pixel(
                mem,
                cpsm,
                t.cbp,
                texclut.cbw,
                texclut.cou * 16 + i,
                texclut.cov,
            )
        } else {
            let (x, y) = csm1_pos(i, t8);
            read_pixel(mem, cpsm, t.cbp, 1, x, y)
        };
        if cpsm == PSMCT32 {
            let e = ((t.csa & 15) * 16 + i) as usize & 255;
            clut[e] = v as u16;
            clut[256 + e] = (v >> 16) as u16;
        } else {
            clut[(t.csa * 16 + i) as usize & 511] = v as u16;
        }
    }
}

/// Colour of palette entry `idx`.
/// assumption: with a 32-bit CLUT only CSA bits 3:0 count.
pub fn clut_lookup(clut: &ClutBuf, cpsm: u32, csa: u32, idx: u32, texa: &Texa) -> u32 {
    if clut_is32(cpsm) {
        let e = ((csa & 15) * 16 + idx) as usize & 255;
        clut[e] as u32 | (clut[256 + e] as u32) << 16
    } else {
        expand16(clut[(csa * 16 + idx) as usize & 511] as u32, texa)
    }
}

/// Fetches one texel as a 32-bit colour. Z modes read like their colour
/// counterparts (Z32 = CT32, Z24 = CT24, Z16 = CT16).
pub fn fetch(mem: &[u8], clut: &ClutBuf, ctx: &DrawCtx, bp: u32, bw: u32, x: u32, y: u32) -> u32 {
    let t = &ctx.tex0;
    let raw = read_pixel(mem, t.psm, bp, bw, x, y);
    match t.psm {
        PSMCT24 | PSMZ24 => expand24(raw, &ctx.texa),
        PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => expand16(raw, &ctx.texa),
        PSMT8 | PSMT8H | PSMT4 | PSMT4HL | PSMT4HH => {
            clut_lookup(clut, t.cpsm, t.csa, raw, &ctx.texa)
        }
        _ => raw,
    }
}

/// assumption: texture sizes above 1024 (TW/TH > 10) are taken as 1024.
#[inline]
pub fn tex_log2(v: u32) -> u32 {
    v.min(10)
}

/// Texel coordinate wrapping (CLAMP WMS / WMT) at one mipmap level.
/// assumption: REGION values are shifted right by the level.
pub fn wrap(c: i32, mode: u32, size: i32, min: i32, max: i32) -> i32 {
    match mode {
        0 => c & (size - 1),
        1 => c.clamp(0, size - 1),
        2 => c.max(min).min(max),
        _ => (c & min) | max,
    }
}

fn texel_at(mem: &[u8], clut: &ClutBuf, ctx: &DrawCtx, lvl: usize, x: i32, y: i32) -> u32 {
    let (bp, bw) = ctx.mip[lvl];
    let w = (1i32 << tex_log2(ctx.tex0.tw)) >> lvl;
    let h = (1i32 << tex_log2(ctx.tex0.th)) >> lvl;
    let c = &ctx.clamp;
    let x = wrap(
        x,
        c.wms,
        w.max(1),
        c.minu as i32 >> lvl,
        c.maxu as i32 >> lvl,
    );
    let y = wrap(
        y,
        c.wmt,
        h.max(1),
        c.minv as i32 >> lvl,
        c.maxv as i32 >> lvl,
    );
    fetch(mem, clut, ctx, bp, bw, x as u32, y as u32)
}

/// assumption: bilinear samples the four texels around (u - 0.5, v - 0.5)
/// with 4-bit weights, rounding down once after both axes.
pub const BILINEAR_HALF_TEXEL: i32 = 8;

fn filtered(
    mem: &[u8],
    clut: &ClutBuf,
    ctx: &DrawCtx,
    lvl: usize,
    u: i32,
    v: i32,
    linear: bool,
) -> u32 {
    let (u, v) = (u >> lvl, v >> lvl);
    if !linear {
        return texel_at(mem, clut, ctx, lvl, u >> 4, v >> 4);
    }
    let (u, v) = (u - BILINEAR_HALF_TEXEL, v - BILINEAR_HALF_TEXEL);
    let (x, y, fu, fv) = (u >> 4, v >> 4, u & 15, v & 15);
    let c00 = texel_at(mem, clut, ctx, lvl, x, y);
    if fu | fv == 0 { return c00; }
    // Four 16-bit lanes. Weights sum to 256, so every intermediate
    // fits without carrying into the next lane. Round only once.
    let lanes = |c:u32| (c & 0x00ff00ff) as u64 | (((c >> 8) & 0x00ff00ff) as u64) << 32;
    let row = |a:u32, y| {
        if fu == 0 { return lanes(a) << 4; }
        let b = texel_at(mem,clut,ctx,lvl,x+1,y);
        lanes(a) * (16-fu) as u64 + lanes(b) * fu as u64
    };
    let top = row(c00,y);
    let sum = if fv == 0 { top << 4 } else {
        let bottom = row(texel_at(mem,clut,ctx,lvl,x,y+1),y+1);
        top * (16-fv) as u64 + bottom * fv as u64
    };
    ((sum >> 8) as u32 & 0x00ff00ff) | ((sum >> 32) as u32 & 0xff00ff00)
}

/// log2(1 / |q|) in 1/16 units.
/// assumption: exponent plus the top four mantissa bits of 1/|q| as an
/// f32 (a linear approximation inside each octave).
pub fn log2_recip_q(q: f32) -> i32 {
    let b = (1.0f32 / q.abs()).to_bits();
    let e = ((b >> 23) & 0xFF) as i32 - 127;
    e * 16 + ((b >> 19) & 15) as i32
}

/// LOD in 1/16 units: K when LCM = 1, else (log2(1/Q) << L) + K.
pub fn lod(tex1: &Tex1, q: f32) -> i32 {
    if tex1.lcm {
        tex1.k
    } else {
        (log2_recip_q(q) << tex1.l) + tex1.k
    }
}

/// assumption: LOD <= 0 magnifies (MMAG at level 0); a nearest-level
/// mipmap rounds LOD to the closest level; a linear one blends levels
/// floor(LOD) and floor(LOD) + 1 with 4-bit weights; levels clamp to MXL.
pub fn sample(mem: &[u8], clut: &ClutBuf, ctx: &DrawCtx, u: i32, v: i32, lod: i32) -> u32 {
    let t1 = &ctx.tex1;
    let mxl = t1.mxl.min(6) as i32;
    if lod <= 0 {
        return filtered(mem, clut, ctx, 0, u, v, t1.mmag);
    }
    match t1.mmin {
        0 | 6 => filtered(mem, clut, ctx, 0, u, v, false),
        1 | 7 => filtered(mem, clut, ctx, 0, u, v, true),
        2 | 4 => {
            let lvl = ((lod + 8) >> 4).min(mxl) as usize;
            filtered(mem, clut, ctx, lvl, u, v, t1.mmin == 4)
        }
        _ => {
            let linear = t1.mmin == 5;
            let l0 = (lod >> 4).min(mxl);
            if l0 >= mxl {
                return filtered(mem, clut, ctx, l0 as usize, u, v, linear);
            }
            let f = lod & 15;
            let a = unpack(filtered(mem, clut, ctx, l0 as usize, u, v, linear));
            let b = unpack(filtered(mem, clut, ctx, l0 as usize + 1, u, v, linear));
            let m = |i: usize| ((a[i] * (16 - f) + b[i] * f) >> 4) as u32;
            pack(m(0), m(1), m(2), m(3))
        }
    }
}

/// Texture function: texel `t`, fragment colour `f` (RGBA, 0x80 = 1.0).
pub fn tfx(t: u32, f: [i32; 4], func: u32, tcc: bool) -> [i32; 4] {
    let t = unpack(t);
    let m = |i: usize| ((t[i] * f[i]) >> 7).min(255);
    match func {
        0 => [m(0), m(1), m(2), if tcc { m(3) } else { f[3] }],
        1 => [t[0], t[1], t[2], if tcc { t[3] } else { f[3] }],
        2 => {
            let h = |i: usize| (m(i) + f[3]).min(255);
            [
                h(0),
                h(1),
                h(2),
                if tcc { (t[3] + f[3]).min(255) } else { f[3] },
            ]
        }
        _ => {
            let h = |i: usize| (m(i) + f[3]).min(255);
            [h(0), h(1), h(2), if tcc { t[3] } else { f[3] }]
        }
    }
}

/// Block size of one mipmap level (assumption for MTBA, see `mip_bases`).
fn level_blocks(psm: u32, w: u32, h: u32) -> u32 {
    (w * h * psm_bits(psm)).div_ceil(8 * 256)
}

/// Base pointers and widths of levels 0..=6.
/// assumption: with MTBA = 1 levels 1-3 follow each other: level n+1
/// starts right after level n's pixels and has half its buffer width
/// (at least 1).
pub fn mip_bases(tex0: &Tex0, tex1: &Tex1, m1: &Miptbp, m2: &Miptbp) -> [(u32, u32); 7] {
    let mut out = [(tex0.tbp0, tex0.tbw); 7];
    for i in 0..3 {
        out[1 + i] = (m1.tbp[i], m1.tbw[i]);
        out[4 + i] = (m2.tbp[i], m2.tbw[i]);
    }
    if tex1.mtba {
        let (w0, h0) = (1u32 << tex_log2(tex0.tw), 1u32 << tex_log2(tex0.th));
        for n in 0..3 {
            let (bp, bw) = out[n];
            let blocks = level_blocks(tex0.psm, (w0 >> n).max(1), (h0 >> n).max(1));
            out[n + 1] = ((bp + blocks) & 0x3FFF, (bw / 2).max(1));
        }
    }
    out
}
