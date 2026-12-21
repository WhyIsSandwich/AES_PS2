//! Rasterization of points, lines, triangles and sprites in 12.4 fixed
//! point. Pixel (px, py) is sampled at (px * 16, py * 16).
//!
//! assumption (fill convention): a triangle covers a sample strictly
//! inside its edges, or on a top / left edge (top-left rule); a sprite
//! covers samples with x0 <= px*16 < x1 and y0 <= py*16 < y1; a point
//! covers the one sample of the 1x1 sprite starting at its position; a
//! line steps its major axis over the half-open range [min, max) and
//! rounds the minor axis to the nearest sample.
//!
//! assumption (interpolation): integer attributes use floor division of
//! the barycentric (or linear) weighted sum; S/T/Q use f64.

use super::pixel::{Frag, shade};
use super::prim::{DrawCtx, Prim, Vertex};
use super::regs::*;
use super::tex::{self, ClutBuf};

/// Draws one primitive into local memory.
pub fn draw(p: &Prim, clut: &ClutBuf, mem: &mut [u8]) {
    match p.kind {
        PRIM_POINT => point(&p.ctx, &p.v[0], clut, mem),
        PRIM_LINE | PRIM_LINE_STRIP => line(&p.ctx, &p.v[0], &p.v[1], clut, mem),
        PRIM_TRIANGLE | PRIM_TRIANGLE_STRIP | PRIM_TRIANGLE_FAN => {
            triangle(&p.ctx, &p.v, clut, mem)
        }
        PRIM_SPRITE => sprite(&p.ctx, &p.v[0], &p.v[1], clut, mem),
        _ => {}
    }
}

#[inline]
fn ceil16(v: i32) -> i32 {
    (v + 15) >> 4
}

/// Texture coordinates (12.4 texels) and LOD of a fragment.
fn texcoord(ctx: &DrawCtx, s: f64, t: f64, q: f64, u: i32, v: i32) -> (i32, i32, i32) {
    if !ctx.attr.tme {
        return (0, 0, 0);
    }
    if ctx.attr.fst {
        // assumption: UV mode computes LOD with Q = 1.
        return (u, v, tex::lod(&ctx.tex1, 1.0));
    }
    let w = (1u32 << tex::tex_log2(ctx.tex0.tw)) as f64 * 16.0;
    let h = (1u32 << tex::tex_log2(ctx.tex0.th)) as f64 * 16.0;
    let fx = |x: f64| {
        x.floor()
            .clamp(i32::MIN as f64 / 2.0, i32::MAX as f64 / 2.0) as i32
    };
    (fx(s / q * w), fx(t / q * h), tex::lod(&ctx.tex1, q as f32))
}

#[allow(clippy::too_many_arguments)]
fn emit(
    ctx: &DrawCtx,
    x: i32,
    y: i32,
    z: u64,
    c: [i32; 4],
    f: i32,
    stq: (f64, f64, f64),
    uv: (i32, i32),
    clut: &ClutBuf,
    mem: &mut [u8],
) {
    let (u, v, lod) = texcoord(ctx, stq.0, stq.1, stq.2, uv.0, uv.1);
    let frag = Frag {
        x,
        y,
        z: z.min(u32::MAX as u64) as u32,
        c,
        f,
        u,
        v,
        lod,
    };
    shade(ctx, clut, mem, &frag);
}

fn rgba(v: &Vertex) -> [i32; 4] {
    v.rgba.map(|c| c as i32)
}

fn point(ctx: &DrawCtx, v: &Vertex, clut: &ClutBuf, mem: &mut [u8]) {
    let stq = (v.s as f64, v.t as f64, v.q as f64);
    emit(
        ctx,
        ceil16(v.x),
        ceil16(v.y),
        v.z as u64,
        rgba(v),
        v.f as i32,
        stq,
        (v.u as i32, v.v as i32),
        clut,
        mem,
    );
}

/// a + floor((b - a) * num / den), den > 0.
#[inline]
fn lerp(a: i64, b: i64, num: i64, den: i64) -> i64 {
    a + ((b - a) * num).div_euclid(den)
}

#[inline]
fn lerp_z(a: u32, b: u32, num: i64, den: i64) -> u64 {
    let d = (b as i128 - a as i128) * num as i128;
    (a as i128 + d.div_euclid(den as i128)).max(0) as u64
}

#[inline]
fn lerp_f(a: f32, b: f32, num: i64, den: i64) -> f64 {
    a as f64 + (b as f64 - a as f64) * num as f64 / den as f64
}

/// Attributes of a fragment at fraction num/den from v0 to v1.
#[allow(clippy::too_many_arguments)]
fn lin_frag(
    ctx: &DrawCtx,
    v0: &Vertex,
    v1: &Vertex,
    num: i64,
    den: i64,
    x: i32,
    y: i32,
    clut: &ClutBuf,
    mem: &mut [u8],
) {
    let c = if ctx.attr.iip {
        let mut c = [0; 4];
        for (i, e) in c.iter_mut().enumerate() {
            *e = lerp(v0.rgba[i] as i64, v1.rgba[i] as i64, num, den) as i32;
        }
        c
    } else {
        rgba(v1)
    };
    let z = lerp_z(v0.z, v1.z, num, den);
    let f = lerp(v0.f as i64, v1.f as i64, num, den) as i32;
    let stq = (
        lerp_f(v0.s, v1.s, num, den),
        lerp_f(v0.t, v1.t, num, den),
        lerp_f(v0.q, v1.q, num, den),
    );
    let uv = (
        lerp(v0.u as i64, v1.u as i64, num, den) as i32,
        lerp(v0.v as i64, v1.v as i64, num, den) as i32,
    );
    emit(ctx, x, y, z, c, f, stq, uv, clut, mem);
}

fn line(ctx: &DrawCtx, v0: &Vertex, v1: &Vertex, clut: &ClutBuf, mem: &mut [u8]) {
    let (dx, dy) = ((v1.x - v0.x) as i64, (v1.y - v0.y) as i64);
    if dx == 0 && dy == 0 {
        return;
    }
    if dx.abs() >= dy.abs() {
        let (lo, hi) = (v0.x.min(v1.x), v0.x.max(v1.x));
        let sc = &ctx.scissor;
        let start = ceil16(lo).max(sc.x0 as i32);
        let end = (ceil16(hi) - 1).min(sc.x1 as i32);
        let (num_sign, den) = if dx > 0 { (1, dx) } else { (-1, -dx) };
        for px in start..=end {
            let num = (px as i64 * 16 - v0.x as i64) * num_sign;
            let y = v0.y as i64 + (dy * num).div_euclid(den);
            let py = ((y + 8) >> 4) as i32;
            lin_frag(ctx, v0, v1, num, den, px, py, clut, mem);
        }
    } else {
        let (lo, hi) = (v0.y.min(v1.y), v0.y.max(v1.y));
        let sc = &ctx.scissor;
        let start = ceil16(lo).max(sc.y0 as i32);
        let end = (ceil16(hi) - 1).min(sc.y1 as i32);
        let (num_sign, den) = if dy > 0 { (1, dy) } else { (-1, -dy) };
        for py in start..=end {
            let num = (py as i64 * 16 - v0.y as i64) * num_sign;
            let x = v0.x as i64 + (dx * num).div_euclid(den);
            let px = ((x + 8) >> 4) as i32;
            lin_frag(ctx, v0, v1, num, den, px, py, clut, mem);
        }
    }
}

fn sprite(ctx: &DrawCtx, v0: &Vertex, v1: &Vertex, clut: &ClutBuf, mem: &mut [u8]) {
    let sc = &ctx.scissor;
    let x_start = ceil16(v0.x.min(v1.x)).max(sc.x0 as i32);
    let x_end = (ceil16(v0.x.max(v1.x)) - 1).min(sc.x1 as i32);
    let y_start = ceil16(v0.y.min(v1.y)).max(sc.y0 as i32);
    let y_end = (ceil16(v0.y.max(v1.y)) - 1).min(sc.y1 as i32);
    if x_start > x_end || y_start > y_end {
        return;
    }
    let (dx, dy) = ((v1.x - v0.x) as i64, (v1.y - v0.y) as i64);
    let (sx, dx) = if dx < 0 { (-1, -dx) } else { (1, dx) };
    let (sy, dy) = if dy < 0 { (-1, -dy) } else { (1, dy) };
    // assumption: a sprite is flat: colour, Z and fog of the second vertex.
    let c = rgba(v1);
    // Flat fills and pixel-for-texel blits have a constant texture
    // gradient. Evaluate the original fixed-point equation at the first
    // clipped pixel, then advance exactly one texel (also for flips).
    if !ctx.attr.tme && !ctx.attr.abe && !ctx.attr.fge && ctx.frame.psm == PSMCT32
        && ctx.frame.fbmsk == 0 && !ctx.test.ate && !ctx.test.date
        && (!ctx.test.zte || (ctx.test.ztst == 1 && ctx.zbuf.zmsk))
    {
        let color = u32::from_le_bytes(v1.rgba) | ((ctx.fba as u32) << 31);
        for y in y_start..=y_end {
            if (ctx.scanmsk == 2 && y & 1 == 1) || (ctx.scanmsk == 3 && y & 1 == 0) { continue; }
            for x in x_start..=x_end {
                let a = super::swizzle::addr_psmct32(ctx.frame.fbp*32,ctx.frame.fbw,x as u32,y as u32);
                super::swizzle::wr32(mem,a,color);
            }
        }
        return;
    }
    let du = v1.u as i64 - v0.u as i64;
    let dv = v1.v as i64 - v0.v as i64;
    if !ctx.attr.tme || (ctx.attr.fst && du.abs() == dx && dv.abs() == dy) {
        let ux = (sx * du.signum()) as i32;
        let vy = (sy * dv.signum()) as i32;
        let u = v0.u as i32 + (x_start * 16 - v0.x) * ux;
        let mut fr = Frag {
            z: v1.z, c, f: v1.f as i32,
            v: v0.v as i32 + (y_start * 16 - v0.y) * vy,
            lod: if ctx.attr.tme { tex::lod(&ctx.tex1,1.0) } else { 0 },
            ..Frag::default()
        };
        for y in y_start..=y_end {
            fr.y = y;
            fr.u = u;
            for x in x_start..=x_end {
                fr.x = x;
                shade(ctx,clut,mem,&fr);
                fr.u += ux * 16;
            }
            fr.v += vy * 16;
        }
        return;
    }
    for py in y_start..=y_end {
        let ny = (py as i64 * 16 - v0.y as i64) * sy;
        let vv = lerp(v0.v as i64, v1.v as i64, ny, dy) as i32;
        let t = lerp_f(v0.t, v1.t, ny, dy);
        for px in x_start..=x_end {
            let nx = (px as i64 * 16 - v0.x as i64) * sx;
            let uu = lerp(v0.u as i64, v1.u as i64, nx, dx) as i32;
            let s = lerp_f(v0.s, v1.s, nx, dx);
            // assumption: Q is interpolated along X like S.
            let q = lerp_f(v0.q, v1.q, nx, dx);
            emit(
                ctx,
                px,
                py,
                v1.z as u64,
                c,
                v1.f as i32,
                (s, t, q),
                (uu, vv),
                clut,
                mem,
            );
        }
    }
}

#[inline]
fn edge(ax: i64, ay: i64, bx: i64, by: i64, px: i64, py: i64) -> i64 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}

/// assumption: top-left rule for samples exactly on an edge.
#[inline]
fn top_left(ax: i64, ay: i64, bx: i64, by: i64) -> bool {
    let (dx, dy) = (bx - ax, by - ay);
    (dy == 0 && dx > 0) || dy < 0
}

fn triangle(ctx: &DrawCtx, v: &[Vertex; 3], clut: &ClutBuf, mem: &mut [u8]) {
    let prov = rgba(&v[2]);
    let (a, mut b, mut c) = (v[0], v[1], v[2]);
    let p = |v: &Vertex| (v.x as i64, v.y as i64);
    let mut area = edge(p(&a).0, p(&a).1, p(&b).0, p(&b).1, p(&c).0, p(&c).1);
    if area == 0 {
        return;
    }
    if area < 0 {
        std::mem::swap(&mut b, &mut c);
        area = -area;
    }
    let vs = [a, b, c];
    let sc = &ctx.scissor;
    let minx = vs.iter().map(|v| v.x).min().unwrap();
    let maxx = vs.iter().map(|v| v.x).max().unwrap();
    let miny = vs.iter().map(|v| v.y).min().unwrap();
    let maxy = vs.iter().map(|v| v.y).max().unwrap();
    let x0 = ceil16(minx).max(sc.x0 as i32);
    let x1 = (maxx >> 4).min(sc.x1 as i32);
    let y0 = ceil16(miny).max(sc.y0 as i32);
    let y1 = (maxy >> 4).min(sc.y1 as i32);
    // Edge e is opposite vertex e: (b, c), (c, a), (a, b).
    let ed = [(b, c), (c, a), (a, b)];
    let tl = ed.map(|(s, e)| top_left(s.x as i64, s.y as i64, e.x as i64, e.y as i64));
    let sum_i = |w: &[i64; 3], f: &dyn Fn(&Vertex) -> i64| -> i64 {
        (w[0] * f(&vs[0]) + w[1] * f(&vs[1]) + w[2] * f(&vs[2])).div_euclid(area)
    };
    let mut row = ed.map(|(s,t)| edge(s.x as i64,s.y as i64,t.x as i64,t.y as i64,
        x0 as i64 * 16,y0 as i64 * 16));
    let dx = ed.map(|(s,t)| (s.y as i64 - t.y as i64) * 16);
    let dy = ed.map(|(s,t)| (t.x as i64 - s.x as i64) * 16);
    let bias = tl.map(|inclusive| (!inclusive) as i64);
    let gradient = ctx.attr.iip && (a.rgba != b.rgba || a.rgba != c.rgba);
    let flat_z = a.z == b.z && a.z == c.z;
    for py in y0..=y1 {
        let mut next = row;
        for i in 0..3 { row[i] += dy[i]; }
        for px in x0..=x1 {
            let w = next;
            for i in 0..3 { next[i] += dx[i]; }
            if ((w[0]-bias[0]) | (w[1]-bias[1]) | (w[2]-bias[2])) < 0 { continue; }
            let col = if gradient {
                let mut col = [0; 4];
                for (i, e) in col.iter_mut().enumerate() {
                    *e = sum_i(&w, &|v| v.rgba[i] as i64) as i32;
                }
                col
            } else {
                prov
            };
            // The three nonnegative weights sum to area. At most
            // u32::MAX * area fits in u64 on the usual GS coordinate range.
            let z = if flat_z {
                a.z as u64
            } else if area <= u32::MAX as i64 {
                (w[0] as u64 * a.z as u64 + w[1] as u64 * b.z as u64
                    + w[2] as u64 * c.z as u64) / area as u64
            } else {
                let s: i128 = (0..3).map(|i| w[i] as i128 * vs[i].z as i128).sum();
                (s / area as i128) as u64
            };
            let f = if ctx.attr.fge { sum_i(&w, &|v| v.f as i64) as i32 } else { 0 };
            let (mut stq, mut uv) = ((0.0, 0.0, 1.0), (0, 0));
            if ctx.attr.tme {
                if ctx.attr.fst {
                    uv = (
                        sum_i(&w, &|v| v.u as i64) as i32,
                        sum_i(&w, &|v| v.v as i64) as i32,
                    );
                } else {
                    let af = area as f64;
                    let fl = |g: &dyn Fn(&Vertex) -> f32| -> f64 {
                        (w[0] as f64 * g(&vs[0]) as f64
                            + w[1] as f64 * g(&vs[1]) as f64
                            + w[2] as f64 * g(&vs[2]) as f64)
                            / af
                    };
                    stq = (fl(&|v| v.s), fl(&|v| v.t), fl(&|v| v.q));
                }
            }
            emit(ctx, px, py, z, col, f, stq, uv, clut, mem);
        }
    }
}
