//! Per-pixel pipeline: scissor, SCANMSK, texture + TFX, fog, alpha
//! test, destination alpha test, depth test, alpha blending, dithering,
//! COLCLAMP, FBA, FBMSK, frame / Z writes.

use super::prim::DrawCtx;
use super::regs::*;
use super::swizzle::{read_pixel, write_pixel};
use super::tex::{self, ClutBuf, pack, to16};

/// One sample produced by the rasterizer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Frag {
    pub x: i32,
    pub y: i32,
    pub z: u32,
    /// Vertex colour, 0..=255 per channel (alpha 0x80 = 1.0).
    pub c: [i32; 4],
    pub f: i32,
    /// Texture coordinates in 12.4 texels, level 0.
    pub u: i32,
    pub v: i32,
    /// LOD in 1/16 units.
    pub lod: i32,
}

/// Largest value a Z storage mode holds.
pub fn z_max(psm: u32) -> u32 {
    match psm {
        PSMZ24 => 0xFF_FFFF,
        PSMZ16 | PSMZ16S => 0xFFFF,
        _ => u32::MAX,
    }
}

/// True for frame buffer modes stored as RGBA5551.
pub fn fb_is16(psm: u32) -> bool {
    matches!(psm, PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S)
}

fn fb_is24(psm: u32) -> bool {
    matches!(psm, PSMCT24 | PSMZ24)
}

/// assumption: a 24-bit frame buffer reads back with alpha 0x80.
pub const FB24_ALPHA: u32 = 0x80;

/// Frame buffer pixel as a 32-bit colour (16-bit channels shifted left
/// by 3, the A bit as 0x80 / 0).
pub fn fb_color(raw: u32, psm: u32) -> u32 {
    if fb_is16(psm) {
        let a = if raw & 0x8000 != 0 { 0x80 } else { 0 };
        pack(
            (raw & 0x1F) << 3,
            (raw >> 5 & 0x1F) << 3,
            (raw >> 10 & 0x1F) << 3,
            a,
        )
    } else if fb_is24(psm) {
        (raw & 0xFF_FFFF) | FB24_ALPHA << 24
    } else {
        raw
    }
}

/// Alpha test (ATST).
pub fn alpha_test(atst: u32, a: i32, aref: u32) -> bool {
    let r = aref as i32;
    match atst {
        0 => false,
        1 => true,
        2 => a < r,
        3 => a <= r,
        4 => a == r,
        5 => a >= r,
        6 => a > r,
        _ => a != r,
    }
}

/// One channel of the blend: (A - B) * C >> 7 + D.
/// assumption: the shift is arithmetic (rounds toward minus infinity);
/// selector 3 behaves like 2 (A/B/D = 0, C = FIX).
pub fn blend_channel(al: &Alpha, cs: i32, cd: i32, as_: i32, ad: i32) -> i32 {
    let sel = |s: u32| match s {
        0 => cs,
        1 => cd,
        _ => 0,
    };
    let c = match al.c {
        0 => as_,
        1 => ad,
        _ => al.fix as i32,
    };
    (((sel(al.a) - sel(al.b)) * c) >> 7) + sel(al.d)
}

/// Runs one fragment through the pipeline.
pub fn shade(ctx: &DrawCtx, clut: &ClutBuf, mem: &mut [u8], fr: &Frag) {
    let (x, y) = (fr.x, fr.y);
    let sc = &ctx.scissor;
    if x < sc.x0 as i32 || x > sc.x1 as i32 || y < sc.y0 as i32 || y > sc.y1 as i32 {
        return;
    }
    match ctx.scanmsk {
        2 if y & 1 == 1 => return,
        3 if y & 1 == 0 => return,
        _ => {}
    }
    let (ux, uy) = (x as u32, y as u32);
    let mut c = fr.c;
    if ctx.attr.tme {
        let t = tex::sample(mem, clut, ctx, fr.u, fr.v, fr.lod);
        c = tex::tfx(t, c, ctx.tex0.tfx, ctx.tex0.tcc);
    }
    if ctx.attr.fge {
        // assumption: C = (F * C + (255 - F) * FOGCOL) >> 8.
        let f = fr.f.clamp(0, 255);
        for (i, e) in c.iter_mut().take(3).enumerate() {
            let fc = (ctx.fogcol >> (8 * i) & 0xFF) as i32;
            *e = (f * *e + (255 - f) * fc) >> 8;
        }
    }
    let t = &ctx.test;
    let (mut w_rgb, mut w_a, mut w_z) = (true, true, true);
    if t.ate && !alpha_test(t.atst, c[3], t.aref) {
        match t.afail {
            0 => return,
            1 => w_z = false,
            2 => {
                w_rgb = false;
                w_a = false;
            }
            _ => {
                w_a = false;
                w_z = false;
            }
        }
    }
    let fb = &ctx.frame;
    let fbp = fb.fbp * 32;
    let dst = read_pixel(mem, fb.psm, fbp, fb.fbw, ux, uy);
    if t.date {
        // assumption: a 24-bit frame buffer has no alpha bit and passes.
        let abit = if fb_is16(fb.psm) {
            Some(dst & 0x8000 != 0)
        } else if fb_is24(fb.psm) {
            None
        } else {
            Some(dst & 0x8000_0000 != 0)
        };
        if abit.is_some_and(|b| b != t.datm) {
            return;
        }
    }
    let zb = &ctx.zbuf;
    let zbp = zb.zbp * 32;
    // assumption: Z beyond the storage mode's range saturates.
    let zs = fr.z.min(z_max(zb.psm));
    // assumption: ZTE = 0 skips the depth test and leaves the Z buffer alone.
    if t.zte {
        let zd = read_pixel(mem, zb.psm, zbp, fb.fbw, ux, uy);
        let pass = match t.ztst {
            0 => false,
            1 => true,
            2 => zs >= zd,
            _ => zs > zd,
        };
        if !pass {
            return;
        }
        if w_z && !zb.zmsk {
            write_pixel(mem, zb.psm, zbp, fb.fbw, ux, uy, zs);
        }
    }
    if !w_rgb && !w_a {
        return;
    }
    let d = tex::unpack(fb_color(dst, fb.psm));
    let blend = ctx.attr.abe && !(ctx.pabe && c[3] & 0x80 == 0);
    let is16 = fb_is16(fb.psm);
    let mut out = [0u32; 4];
    for i in 0..3 {
        let mut v = if blend {
            blend_channel(&ctx.alpha, c[i], d[i], c[3], d[3])
        } else {
            c[i]
        };
        // assumption: dithering only applies to 16-bit frame buffers.
        if ctx.dthe && is16 {
            v += ctx.dimx[(y & 3) as usize][(x & 3) as usize];
        }
        out[i] = if ctx.colclamp {
            v.clamp(0, 255) as u32
        } else {
            (v & 0xFF) as u32
        };
    }
    out[3] = c[3] as u32 & 0xFF;
    if ctx.fba {
        out[3] |= 0x80;
    }
    let new = pack(out[0], out[1], out[2], out[3]);
    let mut mask = fb.fbmsk;
    if !w_rgb {
        mask |= 0x00FF_FFFF;
    }
    if !w_a {
        mask |= 0xFF00_0000;
    }
    let v = if is16 {
        let m = to16(mask);
        (to16(new) & !m) | (dst & m)
    } else {
        let m = if fb_is24(fb.psm) {
            mask | 0xFF00_0000
        } else {
            mask
        };
        (new & !m) | (dst & m)
    };
    write_pixel(mem, fb.psm, fbp, fb.fbw, ux, uy, v);
}
