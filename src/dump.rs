//! Debug dump (F9): [`Ps2::write_dump`] writes everything needed to look
//! at a moment of a game afterwards (and to replay it with the
//! `ps2shot` example) into one folder.
//!
//! Layout of `<dir>/<title or "ps2">_<frame>/`:
//!
//! - `core.state`: the savestate (`Ps2::load_state` / `ps2shot STATE=`).
//! - `frame.png`: the picture on screen (`framebuffer`, k x with the GPU
//!   renderer); `pcrtc.png`: the PCRTC output of local memory at the
//!   native size (what the software renderer shows).
//! - GS local memory views: `display1.png` / `display2.png` (the buffers
//!   DISPFB1 / DISPFB2 read, for circuits in use), `frame1.png` /
//!   `frame2.png` (FRAME_1 / FRAME_2, as tall as the context's scissor),
//!   `zbuf1.png` / `zbuf2.png` (ZBUF_1 / ZBUF_2: the low 24 bits of Z as
//!   RGB), `tex_NN_<TBP0>_<PSM>_<w>x<h>.png` (textures of the last
//!   primitives, indexed ones through their own CLUT), `clut.png` (the
//!   CLUT buffer as 16 x 16 CT32 colours).
//! - `gs_packets.txt`: the GS register-write ring (`Gs::recent`), oldest
//!   first, register names decoded.
//! - `vu0_micro.bin`, `vu0_data.bin`, `vu1_micro.bin`, `vu1_data.bin`.
//! - `report.txt`: `debug_report` (EE / IOP registers, INTC, DMAC, VIF,
//!   GIF, timers, SIF, renderer, the HLE layer's recent calls), the VU
//!   registers, the GS general registers and the list of views.
//!
//! PNGs are written by [`encode_png`] (stored deflate blocks: no
//! compression library, byte-for-byte deterministic). Nothing here
//! changes machine state (the GPU renderer's memory is synced into `Gs`
//! first, as for a savestate).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use aruanps2_vu::Vu;

use crate::gs::regs::*;
use crate::gs::{self, Gs, abgr_to_argb, tex};
use crate::machine::Ps2;

/// Vertex kicks of the register ring searched for textures in use.
pub const TEX_KICKS: usize = 512;
/// Most texture views written.
pub const TEX_VIEWS: usize = 24;
/// Largest side of a view (GS coordinates wrap at 2048).
const MAX_VIEW: u32 = 2048;

impl Ps2 {
    /// Writes a debug dump into a new folder under `dir` (see the module
    /// docs) and returns its path. The folder name is deterministic:
    /// `<title or "ps2">_<frame>`; an existing one is overwritten.
    pub fn write_dump(&mut self, dir: &Path) -> Result<PathBuf, String> {
        self.sync_gs();
        let name = format!(
            "{}_{}",
            folder_name(self.title().unwrap_or("ps2")),
            self.frame_count()
        );
        let out = dir.join(name);
        std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        let put = |file: &str, data: &[u8]| -> Result<(), String> {
            let p = out.join(file);
            std::fs::write(&p, data).map_err(|e| format!("{}: {e}", p.display()))
        };
        put("core.state", &self.save_state())?;
        let (fb, w, h) = self.framebuffer();
        put("frame.png", &encode_png(fb, w, h))?;
        let gs = &self.bus.gs;
        let mut native = Vec::new();
        let (nw, nh) = gs.output(&mut native);
        let mut views = String::new();
        if nw > 0 && nh > 0 {
            put("pcrtc.png", &encode_png(&native, nw, nh))?;
            let _ = writeln!(views, "pcrtc.png: PCRTC output of local memory, {nw}x{nh}");
        }
        for v in gs_views(gs) {
            put(&v.file, &encode_png(&v.px, v.w as usize, v.h as usize))?;
            let _ = writeln!(views, "{}: {}", v.file, v.what);
        }
        put("gs_packets.txt", gs_packets(gs).as_bytes())?;
        let b = &self.bus;
        put("vu0_micro.bin", &b.vu0.micro)?;
        put("vu0_data.bin", &b.vu0.data)?;
        put("vu1_micro.bin", &b.vu1.micro)?;
        put("vu1_data.bin", &b.vu1.data)?;
        let mut r = self.debug_report();
        let _ = writeln!(
            r,
            "\npicture on screen {w}x{h}, scale {} (active {}), GPU renderer {}",
            self.scale(),
            self.active_scale(),
            if self.gpu_active() { "on" } else { "off" }
        );
        r += &vu_report(&self.bus.vu0);
        r += &vu_report(&self.bus.vu1);
        r += &gs_regs_report(&self.bus.gs);
        r += "\nviews:\n";
        r += &views;
        put("report.txt", r.as_bytes())?;
        Ok(out)
    }
}

fn folder_name(t: &str) -> String {
    let s: String = t
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if s.is_empty() || s.chars().all(|c| c == '.') {
        "ps2".into()
    } else {
        s
    }
}

// ---- PNG --------------------------------------------------------------------

fn crc32(data: &[&[u8]]) -> u32 {
    let mut table = [0u32; 256];
    for (i, e) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *e = c;
    }
    let mut c = !0u32;
    for part in data {
        for &b in *part {
            c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    b << 16 | a
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&[kind, data]).to_be_bytes());
}

/// A 0x00RRGGBB picture as an 8-bit RGB PNG (zlib with stored blocks:
/// larger than a compressed one, but deterministic and dependency-free).
/// An empty picture becomes one black pixel.
pub fn encode_png(px: &[u32], w: usize, h: usize) -> Vec<u8> {
    let black = [0u32];
    let (px, w, h) = if w == 0 || h == 0 || px.len() < w * h {
        (&black[..], 1, 1)
    } else {
        (px, w, h)
    };
    let mut raw = Vec::with_capacity(h * (1 + 3 * w));
    for row in px[..w * h].chunks_exact(w) {
        raw.push(0); // filter: none
        for &c in row {
            raw.extend_from_slice(&[(c >> 16) as u8, (c >> 8) as u8, c as u8]);
        }
    }
    let mut z = Vec::with_capacity(raw.len() + raw.len() / 65535 * 5 + 16);
    z.extend_from_slice(&[0x78, 0x01]);
    let blocks = raw.len().div_ceil(65535);
    for (i, part) in raw.chunks(65535).enumerate() {
        z.push((i + 1 == blocks) as u8);
        let n = part.len() as u16;
        z.extend_from_slice(&n.to_le_bytes());
        z.extend_from_slice(&(!n).to_le_bytes());
        z.extend_from_slice(part);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB, no interlace
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &z);
    png_chunk(&mut out, b"IEND", &[]);
    out
}

// ---- GS views ---------------------------------------------------------------

pub fn psm_name(psm: u32) -> &'static str {
    match psm {
        PSMCT32 => "CT32",
        PSMCT24 => "CT24",
        PSMCT16 => "CT16",
        PSMCT16S => "CT16S",
        PSMT8 => "T8",
        PSMT4 => "T4",
        PSMT8H => "T8H",
        PSMT4HL => "T4HL",
        PSMT4HH => "T4HH",
        PSMZ32 => "Z32",
        PSMZ24 => "Z24",
        PSMZ16 => "Z16",
        PSMZ16S => "Z16S",
        _ => "PSM?",
    }
}

/// One picture of local memory.
pub struct View {
    pub file: String,
    pub what: String,
    pub w: u32,
    pub h: u32,
    pub px: Vec<u32>,
}

/// The textures (TEX0 values) the last [`TEX_KICKS`] vertex kicks of the
/// register ring drew with, newest first, without repeats. Kicks before
/// the ring's first TEX0 write of their context use the current TEX0.
pub fn recent_textures(gs: &Gs) -> Vec<u64> {
    let mut tex0: [Option<u64>; 2] = [None, None];
    let mut prim = gs.regs[PRIM as usize];
    let mut prmode = gs.regs[PRMODE as usize];
    let mut cont = gs.regs[PRMODECONT as usize];
    let mut kicks: Vec<u64> = Vec::new();
    for &(r, d) in gs.recent.iter() {
        match r {
            PRIM => prim = d,
            PRMODE => prmode = d,
            PRMODECONT => cont = d,
            TEX0_1 | TEX0_2 => tex0[(r - TEX0_1) as usize] = Some(d),
            TEX2_1 | TEX2_2 => {
                let c = (r - TEX2_1) as usize;
                let base = tex0[c].unwrap_or(gs.regs[TEX0_1 as usize + c]);
                tex0[c] = Some((base & !TEX2_MASK) | (d & TEX2_MASK));
            }
            XYZ2 | XYZF2 | XYZ3 | XYZF3 => {
                let attr = PrimAttr::from(if cont & 1 != 0 { prim } else { prmode });
                if attr.tme {
                    let c = attr.ctxt as usize;
                    kicks.push(tex0[c].unwrap_or(gs.regs[TEX0_1 as usize + c]));
                }
            }
            _ => {}
        }
    }
    // The same texture: the same fields except the CLUT load control and
    // the colour function.
    let key = |v: u64| v & !(7u64 << 61 | 7u64 << 34);
    let mut out: Vec<u64> = Vec::new();
    for &t in kicks.iter().rev().take(TEX_KICKS) {
        if !out.iter().any(|&o| key(o) == key(t)) {
            out.push(t);
            if out.len() == TEX_VIEWS {
                break;
            }
        }
    }
    out
}

/// The palette of an indexed texture, loaded from local memory (the
/// CLUT buffer itself is left alone), as 0xAARRGGBB.
fn palette(gs: &Gs, t: &Tex0) -> Vec<u32> {
    let mut clut: gs::ClutBuf = [0; 512];
    let tc = Texclut::from(gs.regs[TEXCLUT as usize]);
    tex::load_clut(&gs.mem, &mut clut, t, &tc);
    let texa = Texa::from(gs.regs[TEXA as usize]);
    let n = if matches!(t.psm, PSMT8 | PSMT8H) {
        256
    } else {
        16
    };
    (0..n)
        .map(|i| abgr_to_argb(tex::clut_lookup(&clut, t.cpsm, t.csa, i, &texa)))
        .collect()
}

/// Every view of local memory a dump writes.
pub fn gs_views(gs: &Gs) -> Vec<View> {
    let mut v = Vec::new();
    let pm = Pmode::from(gs.pmode);
    for (i, (en, fb, d)) in [
        (pm.en1, gs.dispfb1, gs.display1),
        (pm.en2, gs.dispfb2, gs.display2),
    ]
    .into_iter()
    .enumerate()
    {
        let fb = Dispfb::from(fb);
        let d = Display::from(d);
        if !en || fb.fbw == 0 {
            continue;
        }
        let w = ((d.dw + 1) / (d.magh + 1)).clamp(1, MAX_VIEW);
        let h = ((d.dh + 1) / (d.magv + 1)).clamp(1, MAX_VIEW);
        let (w, h) = (w + fb.dbx.min(MAX_VIEW - w), h + fb.dby.min(MAX_VIEW - h));
        v.push(View {
            file: format!("display{}.png", i + 1),
            what: format!(
                "DISPFB{} FBP {:#X} FBW {} {} DBX {} DBY {}, {w}x{h} from (0, 0)",
                i + 1,
                fb.fbp,
                fb.fbw,
                psm_name(fb.psm),
                fb.dbx,
                fb.dby
            ),
            w,
            h,
            px: gs.decode_area(fb.fbp * 32, fb.fbw, fb.psm, w, h),
        });
    }
    let mut frames: Vec<(u64, u32)> = Vec::new();
    let mut zbufs: Vec<(u64, u64, u32)> = Vec::new();
    for c in 0..2usize {
        let fr = gs.regs[FRAME_1 as usize + c];
        let zb = gs.regs[ZBUF_1 as usize + c];
        let sc = Scissor::from(gs.regs[SCISSOR_1 as usize + c]);
        let h = (sc.y1 + 1).clamp(1, MAX_VIEW);
        let f = Frame::from(fr);
        if f.fbw == 0 {
            continue;
        }
        let w = (f.fbw * 64).min(MAX_VIEW);
        if !frames.contains(&(fr, h)) {
            frames.push((fr, h));
            v.push(View {
                file: format!("frame{}.png", c + 1),
                what: format!(
                    "FRAME_{} FBP {:#X} FBW {} {} FBMSK {:08X}, {w}x{h}",
                    c + 1,
                    f.fbp,
                    f.fbw,
                    psm_name(f.psm),
                    f.fbmsk
                ),
                w,
                h,
                px: gs.decode_area(f.fbp * 32, f.fbw, f.psm, w, h),
            });
        }
        let z = Zbuf::from(zb);
        if !zbufs.contains(&(zb, fr, h)) {
            zbufs.push((zb, fr, h));
            v.push(View {
                file: format!("zbuf{}.png", c + 1),
                what: format!(
                    "ZBUF_{} ZBP {:#X} {} ZMSK {} (width of FRAME_{}), {w}x{h}, low 24 bits of Z as RGB",
                    c + 1,
                    z.zbp,
                    psm_name(z.psm),
                    z.zmsk as u32,
                    c + 1
                ),
                w,
                h,
                px: gs
                    .decode_area(z.zbp * 32, f.fbw, z.psm, w, h)
                    .into_iter()
                    .map(|p| p & 0xFF_FFFF)
                    .collect(),
            });
        }
    }
    for (i, raw) in recent_textures(gs).into_iter().enumerate() {
        let t = Tex0::from(raw);
        let w = 1u32 << t.tw.min(10);
        let h = 1u32 << t.th.min(10);
        let indexed = psm_indexed(t.psm);
        let pal = indexed.then(|| palette(gs, &t));
        let what = if indexed {
            format!(
                "TEX0 {raw:016X}: TBP0 {:#X} TBW {} {} {w}x{h}, CLUT CBP {:#X} {} CSM{} CSA {}",
                t.tbp0,
                t.tbw,
                psm_name(t.psm),
                t.cbp,
                psm_name(t.cpsm),
                t.csm as u32 + 1,
                t.csa
            )
        } else {
            format!(
                "TEX0 {raw:016X}: TBP0 {:#X} TBW {} {} {w}x{h}",
                t.tbp0,
                t.tbw,
                psm_name(t.psm)
            )
        };
        v.push(View {
            file: format!("tex_{i:02}_{:04X}_{}_{w}x{h}.png", t.tbp0, psm_name(t.psm)),
            what,
            w,
            h,
            px: gs.decode_area_clut(t.tbp0, t.tbw.max(1), t.psm, w, h, pal.as_deref()),
        });
    }
    let clut: Vec<u32> = (0..256usize)
        .map(|e| abgr_to_argb(gs.clut[e] as u32 | (gs.clut[256 + e] as u32) << 16))
        .collect();
    v.push(View {
        file: "clut.png".into(),
        what: "CLUT buffer, 256 CT32 entries in rows of 16".into(),
        w: 16,
        h: 16,
        px: clut,
    });
    v
}

// ---- text reports -----------------------------------------------------------

pub fn reg_name(r: u8) -> &'static str {
    match r {
        PRIM => "PRIM",
        RGBAQ => "RGBAQ",
        ST => "ST",
        UV => "UV",
        XYZF2 => "XYZF2",
        XYZ2 => "XYZ2",
        TEX0_1 => "TEX0_1",
        TEX0_2 => "TEX0_2",
        CLAMP_1 => "CLAMP_1",
        CLAMP_2 => "CLAMP_2",
        FOG => "FOG",
        XYZF3 => "XYZF3",
        XYZ3 => "XYZ3",
        TEX1_1 => "TEX1_1",
        TEX1_2 => "TEX1_2",
        TEX2_1 => "TEX2_1",
        TEX2_2 => "TEX2_2",
        XYOFFSET_1 => "XYOFFSET_1",
        XYOFFSET_2 => "XYOFFSET_2",
        PRMODECONT => "PRMODECONT",
        PRMODE => "PRMODE",
        TEXCLUT => "TEXCLUT",
        SCANMSK => "SCANMSK",
        MIPTBP1_1 => "MIPTBP1_1",
        MIPTBP1_2 => "MIPTBP1_2",
        MIPTBP2_1 => "MIPTBP2_1",
        MIPTBP2_2 => "MIPTBP2_2",
        TEXA => "TEXA",
        FOGCOL => "FOGCOL",
        TEXFLUSH => "TEXFLUSH",
        SCISSOR_1 => "SCISSOR_1",
        SCISSOR_2 => "SCISSOR_2",
        ALPHA_1 => "ALPHA_1",
        ALPHA_2 => "ALPHA_2",
        DIMX => "DIMX",
        DTHE => "DTHE",
        COLCLAMP => "COLCLAMP",
        TEST_1 => "TEST_1",
        TEST_2 => "TEST_2",
        PABE => "PABE",
        FBA_1 => "FBA_1",
        FBA_2 => "FBA_2",
        FRAME_1 => "FRAME_1",
        FRAME_2 => "FRAME_2",
        ZBUF_1 => "ZBUF_1",
        ZBUF_2 => "ZBUF_2",
        BITBLTBUF => "BITBLTBUF",
        TRXPOS => "TRXPOS",
        TRXREG => "TRXREG",
        TRXDIR => "TRXDIR",
        HWREG => "HWREG",
        SIGNAL => "SIGNAL",
        FINISH => "FINISH",
        LABEL => "LABEL",
        _ => "?",
    }
}

const PRIM_NAMES: [&str; 8] = [
    "point",
    "line",
    "line strip",
    "triangle",
    "triangle strip",
    "triangle fan",
    "sprite",
    "?",
];

/// A short reading of a register write.
pub fn decode(r: u8, d: u64) -> String {
    let xy = |d: u64| {
        format!(
            "x {:.4} y {:.4}",
            (d & 0xFFFF) as f64 / 16.0,
            (d >> 16 & 0xFFFF) as f64 / 16.0
        )
    };
    match r {
        PRIM => {
            let a = PrimAttr::from(d);
            format!(
                "{} iip {} tme {} fge {} abe {} aa1 {} fst {} ctxt {}",
                PRIM_NAMES[(d & 7) as usize],
                a.iip as u8,
                a.tme as u8,
                a.fge as u8,
                a.abe as u8,
                a.aa1 as u8,
                a.fst as u8,
                a.ctxt as u8 + 1
            )
        }
        RGBAQ => format!(
            "rgba {:02X} {:02X} {:02X} {:02X} q {}",
            d & 0xFF,
            d >> 8 & 0xFF,
            d >> 16 & 0xFF,
            d >> 24 & 0xFF,
            f32::from_bits((d >> 32) as u32)
        ),
        ST => format!(
            "s {} t {}",
            f32::from_bits(d as u32),
            f32::from_bits((d >> 32) as u32)
        ),
        UV => format!(
            "u {:.4} v {:.4}",
            (d & 0x3FFF) as f64 / 16.0,
            (d >> 16 & 0x3FFF) as f64 / 16.0
        ),
        XYZ2 | XYZ3 => format!("{} z {}", xy(d), d >> 32),
        XYZF2 | XYZF3 => format!("{} z {} f {}", xy(d), d >> 32 & 0xFF_FFFF, d >> 56),
        XYOFFSET_1 | XYOFFSET_2 => format!(
            "ofx {:.4} ofy {:.4}",
            (d & 0xFFFF) as f64 / 16.0,
            (d >> 32 & 0xFFFF) as f64 / 16.0
        ),
        TEX0_1 | TEX0_2 => {
            let t = Tex0::from(d);
            format!(
                "tbp0 {:#X} tbw {} {} {}x{} tcc {} tfx {} cbp {:#X} {} csm{} csa {} cld {}",
                t.tbp0,
                t.tbw,
                psm_name(t.psm),
                1u32 << t.tw.min(31),
                1u32 << t.th.min(31),
                t.tcc as u8,
                t.tfx,
                t.cbp,
                psm_name(t.cpsm),
                t.csm as u8 + 1,
                t.csa,
                t.cld
            )
        }
        FRAME_1 | FRAME_2 => {
            let f = Frame::from(d);
            format!(
                "fbp {:#X} fbw {} {} fbmsk {:08X}",
                f.fbp,
                f.fbw,
                psm_name(f.psm),
                f.fbmsk
            )
        }
        ZBUF_1 | ZBUF_2 => {
            let z = Zbuf::from(d);
            format!("zbp {:#X} {} zmsk {}", z.zbp, psm_name(z.psm), z.zmsk as u8)
        }
        SCISSOR_1 | SCISSOR_2 => {
            let s = Scissor::from(d);
            format!("x {}..={} y {}..={}", s.x0, s.x1, s.y0, s.y1)
        }
        BITBLTBUF => format!(
            "src {:#X} bw {} {} -> dst {:#X} bw {} {}",
            d & 0x3FFF,
            d >> 16 & 0x3F,
            psm_name((d >> 24 & 0x3F) as u32),
            d >> 32 & 0x3FFF,
            d >> 48 & 0x3F,
            psm_name((d >> 56 & 0x3F) as u32)
        ),
        TRXPOS => format!(
            "src ({}, {}) dst ({}, {}) dir {}",
            d & 0x7FF,
            d >> 16 & 0x7FF,
            d >> 32 & 0x7FF,
            d >> 48 & 0x7FF,
            d >> 59 & 3
        ),
        TRXREG => format!("{}x{}", d & 0xFFF, d >> 32 & 0xFFF),
        TRXDIR => match d & 3 {
            0 => "host -> local".into(),
            1 => "local -> host".into(),
            2 => "local -> local".into(),
            _ => "off".into(),
        },
        SIGNAL | LABEL => format!("id {:08X} mask {:08X}", d as u32, (d >> 32) as u32),
        _ => String::new(),
    }
}

/// The register-write ring, oldest first.
pub fn gs_packets(gs: &Gs) -> String {
    let n = gs.recent.len();
    let mut s = format!(
        "GS register writes (last {n} of a {}-entry ring), oldest first\n",
        gs::RECENT_LEN
    );
    for (i, &(r, d)) in gs.recent.iter().enumerate() {
        let _ = writeln!(
            s,
            "{:5} {r:02X} {:<10} {d:016X}  {}",
            i as isize - n as isize,
            reg_name(r),
            decode(r, d)
        );
    }
    s
}

/// The GS general registers that are not zero.
fn gs_regs_report(gs: &Gs) -> String {
    let mut s = String::from("\nGS general registers (non-zero):\n");
    for (i, &v) in gs.regs.iter().enumerate() {
        if v != 0 {
            let r = i as u8;
            let _ = writeln!(
                s,
                "  {r:02X} {:<10} {v:016X}  {}",
                reg_name(r),
                decode(r, v)
            );
        }
    }
    let _ = writeln!(
        s,
        "DISPFB1 {:016X} DISPLAY1 {:016X} DISPFB2 {:016X} DISPLAY2 {:016X} BGCOLOR {:06X} CBP0 {:#X} CBP1 {:#X}",
        gs.dispfb1, gs.display1, gs.dispfb2, gs.display2, gs.bgcolor, gs.cbp0, gs.cbp1
    );
    s
}

fn vu_report(v: &Vu) -> String {
    let mut s = format!(
        "\nVU{} {} tpc {:04X} cycle {} status {:04X} mac {:04X} clip {:08X} q {} p {} i {} r {:08X} top {:03X} itop {:03X} cmsar0 {:04X}\n",
        v.unit,
        if v.running() { "running" } else { "idle" },
        v.tpc,
        v.cycle,
        v.status,
        v.mac,
        v.clip,
        f32::from_bits(v.q),
        f32::from_bits(v.p),
        f32::from_bits(v.i),
        v.r,
        v.top,
        v.itop,
        v.cmsar0
    );
    let f = |q: &[u32; 4]| {
        format!(
            "{:08X} {:08X} {:08X} {:08X} ({} {} {} {})",
            q[0],
            q[1],
            q[2],
            q[3],
            f32::from_bits(q[0]),
            f32::from_bits(q[1]),
            f32::from_bits(q[2]),
            f32::from_bits(q[3])
        )
    };
    for (i, q) in v.vf.iter().enumerate() {
        let _ = writeln!(s, "  vf{i:02} {}", f(q));
    }
    let _ = writeln!(s, "  acc  {}", f(&v.acc));
    s += "  vi";
    for (i, x) in v.vi.iter().enumerate() {
        let _ = write!(s, " {i}:{x:04X}");
    }
    s += "\n";
    s
}
