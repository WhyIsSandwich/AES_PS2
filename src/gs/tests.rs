//! GS tests, from the GS User's Manual's tables and formulas.

use super::gif::*;
use super::swizzle::*;
use super::tex;
use super::*;

const ZBP: u64 = 0x80; // Z buffer page (1 MiB)
const IIP: u64 = 1 << 3;
const TME: u64 = 1 << 4;
const FGE: u64 = 1 << 5;
const ABE: u64 = 1 << 6;
const FST: u64 = 1 << 8;
const CTXT: u64 = 1 << 9;
/// TEST: ZTE = 1, ZTST = ALWAYS.
const TEST_Z_ALWAYS: u64 = (1 << 16) | (1 << 17);

fn frame(fbp: u64, fbw: u64, psm: u32, msk: u32) -> u64 {
    fbp | fbw << 16 | (psm as u64) << 24 | (msk as u64) << 32
}

fn scissor(x0: u64, x1: u64, y0: u64, y1: u64) -> u64 {
    x0 | x1 << 16 | y0 << 32 | y1 << 48
}

fn new_gs() -> Gs {
    let mut g = Gs::new();
    g.write_reg(FRAME_1, frame(0, 1, PSMCT32, 0));
    g.write_reg(SCISSOR_1, scissor(0, 63, 0, 63));
    g.write_reg(TEST_1, TEST_Z_ALWAYS);
    g.write_reg(ZBUF_1, ZBP | 1 << 32);
    g
}

fn rgba(r: u64, g: u64, b: u64, a: u64) -> u64 {
    r | g << 8 | b << 16 | a << 24 | (1.0f32.to_bits() as u64) << 32
}

/// XYZ2 data for pixel coordinates.
fn xyz(x: i32, y: i32, z: u32) -> u64 {
    ((x * 16) as u64 & 0xFFFF) | ((y * 16) as u64 & 0xFFFF) << 16 | (z as u64) << 32
}

fn sprite(g: &mut Gs, x0: i32, y0: i32, x1: i32, y1: i32, color: u64, flags: u64) {
    g.write_reg(PRIM, PRIM_SPRITE as u64 | flags);
    g.write_reg(RGBAQ, color);
    g.write_reg(XYZ2, xyz(x0, y0, 0));
    g.write_reg(XYZ2, xyz(x1, y1, 0));
}

fn fb(g: &Gs, x: u32, y: u32) -> u32 {
    read_pixel(&g.mem, PSMCT32, 0, 1, x, y)
}

#[test]
fn bilinear_matches_channel_math_at_every_subtexel() {
    let mut g = new_gs();
    let mut ctx = prim::DrawCtx::default();
    ctx.tex0.tw = 1;
    ctx.tex0.th = 1;
    ctx.tex1.mmag = true;
    ctx.mip[0] = (0,1);
    let colors = [0xff00_5732,0xffff_ffff,0x0aea_98ff,0xffff_0004];
    for (i,c) in colors.iter().enumerate() {
        write_pixel(&mut g.mem,PSMCT32,0,1,i as u32%2,i as u32/2,*c);
    }
    for y in 0..16 {
        for x in 0..16 {
            let weights = [(16-x)*(16-y),x*(16-y),(16-x)*y,x*y];
            let out = tex::sample(&g.mem,&g.clut,&ctx,x+8,y+8,0);
            for shift in [0,8,16,24] {
                let sum:u32 = colors.iter().zip(weights)
                    .map(|(&c,w)| ((c>>shift)&255u32)*w as u32).sum();
                assert_eq!((out>>shift)&255u32,sum>>8);
            }
        }
    }
}

#[test]
fn clipped_sprite_fast_paths_match_individual_fragments() {
    use prim::{DrawCtx,Prim,Vertex};
    let mut g = new_gs();
    for y in 0..16 {
        for x in 0..16 {
            write_pixel(&mut g.mem,PSMCT32,64,1,x,y,0xff00_0000 | (y<<8) | x);
        }
    }
    let mut ctx=DrawCtx::default();
    ctx.frame.fbw=1;
    ctx.fba=true;
    ctx.scissor=Scissor::from(scissor(2,8,1,6));
    ctx.tex0.tw=4;
    ctx.tex0.th=4;
    ctx.tex0.tfx=1;
    ctx.tex0.tcc=true;
    ctx.mip[0]=(64,1);
    ctx.attr.fst=true;
    let v0=Vertex{x:165,y:5,u:0,v:128,..Default::default()};
    let v1=Vertex{x:5,y:133,u:160,v:0,rgba:[54,12,17,14],..Default::default()};
    for textured in [false,true] {
        ctx.attr.tme=textured;
        for mask in [0,2,3] {
            ctx.scanmsk=mask;
            let mut reference=g.mem.clone();
            raster::draw(&Prim{kind:PRIM_SPRITE,ctx,v:[v0,v1,v1],nv:2},&g.clut,&mut g.mem);
            for y in 1..=6 {
                for x in 2..=8 {
                    let fr=pixel::Frag{x,y,c:[54,12,17,14],u:165-16*x,v:133-16*y,..Default::default()};
                    pixel::shade(&ctx,&g.clut,&mut reference,&fr);
                }
            }
            assert!(reference==g.mem);
        }
    }
}

fn count_set(g: &Gs, w: u32, h: u32) -> usize {
    let mut n = 0;
    for y in 0..h {
        for x in 0..w {
            n += (fb(g, x, y) != 0) as usize;
        }
    }
    n
}

/// Deterministic test pattern.
fn lcg(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
    (*seed >> 8) ^ (*seed << 13)
}

fn pack_pixels(bits: u32, px: &[u32]) -> Vec<u64> {
    let mut out = Vec::new();
    let (mut acc, mut n) = (0u128, 0u32);
    for &p in px {
        acc |= ((p as u128) & ((1u128 << bits) - 1)) << n;
        n += bits;
        while n >= 64 {
            out.push(acc as u64);
            acc >>= 64;
            n -= 64;
        }
    }
    if n > 0 {
        out.push(acc as u64);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn start_upload(g: &mut Gs, bp: u32, bw: u32, psm: u32, x: u32, y: u32, w: u32, h: u32) {
    g.write_reg(
        BITBLTBUF,
        (bp as u64) << 32 | (bw as u64) << 48 | (psm as u64) << 56,
    );
    g.write_reg(TRXPOS, (x as u64) << 32 | (y as u64) << 48);
    g.write_reg(TRXREG, w as u64 | (h as u64) << 32);
    g.write_reg(TRXDIR, 0);
}

fn upload(g: &mut Gs, bp: u32, bw: u32, psm: u32, w: u32, h: u32, px: &[u32]) {
    start_upload(g, bp, bw, psm, 0, 0, w, h);
    for d in pack_pixels(psm_bits(psm), px) {
        g.write_reg(HWREG, d);
    }
}

fn tex0(tbp: u64, tbw: u64, psm: u32, tw: u64, th: u64, tcc: bool, tfx: u64) -> u64 {
    tbp | tbw << 14 | (psm as u64) << 20 | tw << 26 | th << 30 | (tcc as u64) << 34 | tfx << 35
}

fn clut_fields(cbp: u64, cpsm: u32, csm: bool, csa: u64, cld: u64) -> u64 {
    cbp << 37 | (cpsm as u64) << 51 | (csm as u64) << 55 | csa << 56 | cld << 61
}

fn rgb(c: u32) -> [u32; 4] {
    [c & 0xFF, c >> 8 & 0xFF, c >> 16 & 0xFF, c >> 24]
}

// ---------------------------------------------------------------- swizzle

#[test]
fn ct32_known_addresses() {
    assert_eq!(addr_psmct32(0, 1, 0, 0), 0);
    assert_eq!(addr_psmct32(0, 1, 1, 0), 1);
    assert_eq!(addr_psmct32(0, 1, 0, 1), 2);
    assert_eq!(addr_psmct32(0, 1, 2, 0), 4);
    assert_eq!(addr_psmct32(0, 1, 0, 2), 16, "column 1");
    assert_eq!(addr_psmct32(0, 1, 8, 0), 64, "block 1");
    assert_eq!(addr_psmct32(0, 1, 0, 8), 128, "block 2");
    assert_eq!(addr_psmct32(0, 1, 16, 0), 256, "block 4");
    assert_eq!(addr_psmct32(0, 1, 32, 0), 16 * 64, "block 16");
    assert_eq!(addr_psmct32(0, 2, 64, 0), 2048, "page 1");
    assert_eq!(
        addr_psmct32(0, 2, 0, 32),
        4096,
        "page 2 with two pages per row"
    );
    assert_eq!(addr_psmct32(1, 1, 0, 0), 64, "BP in blocks");
}

#[test]
fn every_page_table_is_a_bijection() {
    fn check(t: &[u16]) {
        let mut seen = vec![false; t.len()];
        for &v in t {
            assert!(!seen[v as usize], "offset {v} twice");
            seen[v as usize] = true;
        }
    }
    check(&PAGE32);
    check(&PAGE16);
    check(&PAGE16S);
    check(&PAGE8);
    check(&PAGE4);
}

#[test]
fn page_tables_follow_the_manuals_block_arrangement() {
    for by in 0..4 {
        for bx in 0..8 {
            assert_eq!(PAGE32[by * 8 * 64 + bx * 8] / 64, BLOCK32[by][bx] as u16);
            assert_eq!(PAGE8[by * 16 * 128 + bx * 16] / 256, BLOCK32[by][bx] as u16);
        }
    }
    for by in 0..8 {
        for bx in 0..4 {
            assert_eq!(PAGE16[by * 8 * 64 + bx * 16] / 128, BLOCK16[by][bx] as u16);
            assert_eq!(
                PAGE16S[by * 8 * 64 + bx * 16] / 128,
                BLOCK16S[by][bx] as u16
            );
            assert_eq!(PAGE4[by * 16 * 128 + bx * 32] / 512, BLOCK16[by][bx] as u16);
        }
    }
    // Column of 8x2 words.
    for y in 0..2 {
        for x in 0..8 {
            assert_eq!(PAGE32[y * 64 + x], COLUMN32[y][x] as u16);
        }
    }
}

#[test]
fn z_modes_are_colour_modes_with_block_xor_24() {
    for y in 0..64 {
        for x in 0..64 {
            assert_eq!(
                addr_psmz32(0, 1, x, y % 32) ^ addr_psmct32(0, 1, x, y % 32),
                24 * 64
            );
            assert_eq!(addr_psmz16(0, 1, x, y) ^ addr_psmct16(0, 1, x, y), 24 * 128);
            assert_eq!(
                addr_psmz16s(0, 1, x, y) ^ addr_psmct16s(0, 1, x, y),
                24 * 128
            );
        }
    }
}

#[test]
fn ct16_pixels_pair_in_ct32_words() {
    for y in 0..2 {
        for x in 0..8 {
            let a = addr_psmct16(0, 1, x, y);
            let b = addr_psmct16(0, 1, x + 8, y);
            assert_eq!(a / 2, b / 2);
            assert_eq!((a & 1, b & 1), (0, 1));
            assert_eq!(a / 2, addr_psmct32(0, 1, x, y));
        }
    }
    // CT16 blocks are 16x8: block 1 is below block 0, block 2 right of it.
    assert_eq!(addr_psmct16(0, 1, 0, 8) / 128, 1);
    assert_eq!(addr_psmct16(0, 1, 16, 0) / 128, 2);
    assert_eq!(addr_psmct16s(0, 1, 32, 0) / 128, 16);
    assert_eq!(addr_psmct16s(0, 1, 0, 32) / 128, 4);
}

#[test]
fn t8_column_layout() {
    // Column 0 (rows 0-3) fills bytes 0..64 of the block.
    let mut seen = [false; 64];
    for y in 0..4 {
        for x in 0..16 {
            let a = addr_psmt8(0, 2, x, y);
            assert!(a < 64);
            seen[a] = true;
        }
    }
    assert!(seen.iter().all(|&s| s));
    assert_eq!(addr_psmt8(0, 2, 0, 0), 0);
    assert_eq!(addr_psmt8(0, 2, 1, 0), 4, "word 1, byte 0");
    assert_eq!(addr_psmt8(0, 2, 8, 0), 2, "right half: byte 2");
    assert_eq!(addr_psmt8(0, 2, 0, 1), 8, "word 2");
    assert_eq!(
        addr_psmt8(0, 2, 0, 2),
        33,
        "rows 2-3 rotated: word 8, byte 1"
    );
    assert_eq!(addr_psmt8(0, 2, 4, 2), 1, "word 0, byte 1");
    assert_eq!(addr_psmt8(0, 2, 0, 4), 96, "odd column rotates rows 0-1");
    assert_eq!(addr_psmt8(0, 2, 0, 6), 65, "odd column rows 2-3 unrotated");
    assert_eq!(addr_psmt8(0, 2, 16, 0) / 256, 1);
    assert_eq!(addr_psmt8(0, 2, 0, 16) / 256, 2);
    assert_eq!(addr_psmt8(0, 2, 128, 0) / 8192, 1, "page 1 at x = 128");
}

#[test]
fn t4_column_layout() {
    assert_eq!(addr_psmt4(0, 2, 0, 0), 0);
    assert_eq!(addr_psmt4(0, 2, 1, 0), 8);
    assert_eq!(addr_psmt4(0, 2, 2, 0), 32);
    assert_eq!(addr_psmt4(0, 2, 3, 0), 40);
    assert_eq!(addr_psmt4(0, 2, 8, 0), 2);
    assert_eq!(addr_psmt4(0, 2, 16, 0), 4);
    assert_eq!(addr_psmt4(0, 2, 24, 0), 6);
    assert_eq!(addr_psmt4(0, 2, 0, 1), 16);
    assert_eq!(addr_psmt4(0, 2, 0, 2), 65);
    assert_eq!(addr_psmt4(0, 2, 4, 2), 1);
    assert_eq!(addr_psmt4(0, 2, 32, 0) / 512, 2, "blocks are 32 wide");
    assert_eq!(addr_psmt4(0, 2, 0, 16) / 512, 1, "and 16 tall");
    let mut seen = [false; 128];
    for y in 0..4 {
        for x in 0..32 {
            seen[addr_psmt4(0, 2, x, y)] = true;
        }
    }
    assert!(seen.iter().all(|&s| s));
}

#[test]
fn t8_matches_its_ct32_view_byte_lanes() {
    // A T8 picture written byte by byte, seen through the CT32 word of
    // the same block.
    let mut g = Gs::new();
    for y in 0..16 {
        for x in 0..16 {
            write_pixel(&mut g.mem, PSMT8, 0, 2, x, y, y * 16 + x);
        }
    }
    let w = read_pixel(&g.mem, PSMCT32, 0, 1, 0, 0);
    // Word 0 holds (0,0) byte 0, (4,2) byte 1, (8,0) byte 2, (12,2) byte 3.
    assert_eq!(w, (2 * 16 + 4) << 8 | 8 << 16 | (2 * 16 + 12) << 24);
}

#[test]
fn high_modes_share_a_ct32_word() {
    let mut g = Gs::new();
    write_pixel(&mut g.mem, PSMCT24, 0, 1, 3, 3, 0x123456);
    write_pixel(&mut g.mem, PSMT4HL, 0, 1, 3, 3, 0xA);
    write_pixel(&mut g.mem, PSMT4HH, 0, 1, 3, 3, 0xB);
    assert_eq!(read_pixel(&g.mem, PSMCT32, 0, 1, 3, 3), 0xBA12_3456);
    write_pixel(&mut g.mem, PSMT8H, 0, 1, 3, 3, 0xC7);
    assert_eq!(read_pixel(&g.mem, PSMCT32, 0, 1, 3, 3), 0xC712_3456);
    assert_eq!(read_pixel(&g.mem, PSMT4HH, 0, 1, 3, 3), 0xC);
    assert_eq!(read_pixel(&g.mem, PSMT4HL, 0, 1, 3, 3), 0x7);
    assert_eq!(read_pixel(&g.mem, PSMCT24, 0, 1, 3, 3), 0x123456);
}

// -------------------------------------------------------------- transfers

const ALL_PSM: [u32; 13] = [
    PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMT8H, PSMT4HL, PSMT4HH, PSMZ32, PSMZ24,
    PSMZ16, PSMZ16S,
];

#[test]
fn gpu_upload_batches_preserve_partial_pixels_and_cursor() {
    for mode in [PSMCT32,PSMCT24,PSMCT16,PSMT8,PSMT4] {
        let (mut a,mut b) = (new_gs(),new_gs());
        b.local_draw = false;
        b.events = Some(Vec::new());
        for gs in [&mut a,&mut b] {
            gs.write_reg(BITBLTBUF,(mode as u64)<<56);
            gs.write_reg(TRXREG, 13 | (41<<32));
            gs.write_reg(TRXDIR,0);
        }
        let mut words = Vec::new();
        for n in 0..300u64 {
            let d = 0xabcdef0123456789 ^ n;
            if a.xfer.dir != 0 { words.push(d); }
            a.write_hwreg(d);
            b.write_hwreg(d);
            assert_eq!(a.xfer,b.xfer);
        }
        let mut packed = Vec::new();
        for e in b.events.unwrap() {
            if let GsEvent::ImageBatch{words,len}=e {packed.extend_from_slice(&words[..len as usize]);}
        }
        assert_eq!(packed,words);
    }
}

#[test]
fn path2_and_path3_image_runs_match_single_words_including_rgb24_and_padding() {
    for path in [1, 2] {
        compare_image_runs(path);
    }
}

fn compare_image_runs(path: usize) {
    for mode in ALL_PSM {
        for chunk in [2, 3, 7, 16] {
            let (mut a, mut b) = (new_gs(), new_gs());
            let (mut fast, mut slow) = (Gif::new(), Gif::new());
            for gs in [&mut a, &mut b] {
                gs.local_draw = false;
                gs.events = Some(Vec::new());
                gs.write_reg(BITBLTBUF, (mode as u64)<<56);
                gs.write_reg(TRXREG, 13 | (41<<32));
                gs.write_reg(TRXDIR, 0);
                gs.write_hwreg(0x123456789abcedef);
            }
            let t = tag(150, true, None, FLG_IMAGE, 1, 0);
            fast.qword(path, t, &mut a);
            slow.qword(path, t, &mut b);
            let data: Vec<_> = (0..152u32).map(|x| [x, x+1, x*101, !x]).collect();
            let mut at = 0;
            let mut batches = 0;
            while at < 150 {
                let input = &data[at..(at+chunk).min(data.len())];
                let (n, event) = if let Some(run) = fast.images(path, input, &mut a) {
                    batches += 1;
                    run
                } else {
                    (1, fast.qword(path, input[0], &mut a))
                };
                for (i, &q) in input[..n].iter().enumerate() {
                    let step = slow.qword(path, q, &mut b);
                    if i+1 == n { assert_eq!(step, event); }
                }
                assert_eq!(a.xfer, b.xfer);
                at += n;
            }
            assert!(batches > 0 && !fast.in_packet(path));
            assert_eq!(a.events, b.events);
        }
    }
}

#[test]
fn host_transfers_round_trip_in_every_mode() {
    for psm in ALL_PSM {
        let mut g = Gs::new();
        let (w, h) = (24, 10);
        let bits = psm_bits(psm);
        let mut seed = psm + 1;
        let px: Vec<u32> = (0..w * h)
            .map(|_| lcg(&mut seed) & ((1u64 << bits) - 1) as u32)
            .collect();
        let bw = 2;
        start_upload(&mut g, 0x40, bw, psm, 5, 3, w, h);
        let words = pack_pixels(bits, &px);
        for &d in &words {
            g.write_reg(HWREG, d);
        }
        assert!(!g.transfer_active(), "psm {psm:#x}: transfer complete");
        for y in 0..h {
            for x in 0..w {
                assert_eq!(
                    read_pixel(&g.mem, psm, 0x40, bw, 5 + x, 3 + y),
                    px[(y * w + x) as usize],
                    "psm {psm:#x} at {x},{y}"
                );
            }
        }
        // Back to the host.
        g.write_reg(BITBLTBUF, 0x40 | (bw as u64) << 16 | (psm as u64) << 24);
        g.write_reg(TRXPOS, 5 | 3 << 16);
        g.write_reg(TRXDIR, 1);
        let back: Vec<u64> = std::iter::from_fn(|| g.read_transfer()).collect();
        assert_eq!(back, words, "psm {psm:#x} read back");
        assert_eq!(g.read_transfer(), None);
    }
}

#[test]
fn local_to_local_copy_follows_dir() {
    let mut g = Gs::new();
    for x in 0..8 {
        write_pixel(&mut g.mem, PSMCT32, 0, 1, x, 0, 100 + x);
    }
    let copy = |g: &mut Gs, dir: u64| {
        g.write_reg(BITBLTBUF, 1 << 16 | 1 << 48);
        g.write_reg(TRXPOS, 1 << 32 | dir << 59);
        g.write_reg(TRXREG, 8 | 1 << 32);
        g.write_reg(TRXDIR, 2);
    };
    let mut g2 = Gs::new();
    g2.mem.copy_from_slice(&g.mem);
    // Right to left: a correct overlapping move by one pixel.
    copy(&mut g, 2);
    for x in 1..9 {
        assert_eq!(read_pixel(&g.mem, PSMCT32, 0, 1, x, 0), 100 + x - 1);
    }
    // Left to right smears the first pixel.
    copy(&mut g2, 0);
    for x in 1..9 {
        assert_eq!(read_pixel(&g2.mem, PSMCT32, 0, 1, x, 0), 100);
    }
}

#[test]
fn local_copy_between_buffers_and_modes() {
    let mut g = Gs::new();
    for y in 0..4 {
        for x in 0..4 {
            write_pixel(&mut g.mem, PSMCT16, 0, 1, x, y, 0x1000 + y * 4 + x);
        }
    }
    g.write_reg(
        BITBLTBUF,
        (PSMCT16 as u64) << 24 | 1 << 16 | 0x100 << 32 | 1 << 48 | (PSMCT16S as u64) << 56,
    );
    g.write_reg(TRXPOS, 2 << 32 | 2 << 48);
    g.write_reg(TRXREG, 4 | 4 << 32);
    g.write_reg(TRXDIR, 2);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(
                read_pixel(&g.mem, PSMCT16S, 0x100, 1, 2 + x, 2 + y),
                0x1000 + y * 4 + x
            );
        }
    }
}

// ------------------------------------------------------------ primitives

#[test]
fn sprite_fill_convention() {
    let mut g = new_gs();
    sprite(&mut g, 0, 0, 4, 4, rgba(255, 0, 0, 0x80), 0);
    assert_eq!(count_set(&g, 16, 16), 16);
    assert_ne!(fb(&g, 3, 3), 0);
    assert_eq!(fb(&g, 4, 0), 0);
    // Half-pixel coordinates: samples at 1..=4.
    let mut g = new_gs();
    g.write_reg(PRIM, PRIM_SPRITE as u64);
    g.write_reg(RGBAQ, rgba(1, 0, 0, 0));
    g.write_reg(XYZ2, 8 | 8 << 16);
    g.write_reg(XYZ2, 72 | 72 << 16);
    assert_eq!(count_set(&g, 16, 16), 16);
    assert_eq!(fb(&g, 0, 0), 0);
    assert_ne!(fb(&g, 1, 1), 0);
    assert_ne!(fb(&g, 4, 4), 0);
    assert_eq!(fb(&g, 5, 4), 0);
}

#[test]
fn sprite_vertices_in_any_order() {
    let mut a = new_gs();
    sprite(&mut a, 2, 2, 6, 5, rgba(9, 9, 9, 9), 0);
    let mut b = new_gs();
    sprite(&mut b, 6, 5, 2, 2, rgba(9, 9, 9, 9), 0);
    assert!(a.mem == b.mem);
    assert_eq!(count_set(&a, 16, 16), 12);
}

#[test]
fn xyoffset_moves_the_window() {
    let mut g = new_gs();
    g.write_reg(XYOFFSET_1, (100 * 16) | ((50 * 16) as u64) << 32);
    sprite(&mut g, 102, 53, 103, 54, rgba(7, 0, 0, 0), 0);
    assert_eq!(fb(&g, 2, 3) & 0xFF, 7);
    assert_eq!(count_set(&g, 64, 64), 1);
}

#[test]
fn context_2_uses_its_own_registers() {
    let mut g = new_gs();
    g.write_reg(FRAME_2, frame(4, 1, PSMCT32, 0));
    g.write_reg(SCISSOR_2, scissor(0, 63, 0, 63));
    g.write_reg(TEST_2, TEST_Z_ALWAYS);
    g.write_reg(ZBUF_2, ZBP | 1 << 32);
    sprite(&mut g, 0, 0, 1, 1, rgba(5, 0, 0, 0), CTXT);
    assert_eq!(fb(&g, 0, 0), 0);
    assert_eq!(read_pixel(&g.mem, PSMCT32, 4 * 32, 1, 0, 0), 5);
}

/// ALPHA = Cs * FIX(0x80) >> 7 + Cd: drawing adds, so overlaps show.
fn additive(g: &mut Gs) {
    g.write_reg(ALPHA_1, 2 << 2 | 2 << 4 | 1 << 6 | 0x80 << 32);
}

#[test]
fn triangles_sharing_edges_cover_each_pixel_once() {
    let mut g = new_gs();
    additive(&mut g);
    g.write_reg(PRIM, PRIM_TRIANGLE as u64 | ABE);
    g.write_reg(RGBAQ, rgba(1, 0, 0, 0x80));
    for (x, y) in [(0, 0), (8, 0), (0, 8), (8, 0), (8, 8), (0, 8)] {
        g.write_reg(XYZ2, xyz(x, y, 0));
    }
    for y in 0..10 {
        for x in 0..10 {
            let inside = x < 8 && y < 8;
            assert_eq!(fb(&g, x, y) & 0xFF, inside as u32, "pixel {x},{y}");
        }
    }
    // A fan of four triangles around a centre, fractional coordinates.
    let mut g = new_gs();
    additive(&mut g);
    g.write_reg(PRIM, PRIM_TRIANGLE_FAN as u64 | ABE);
    g.write_reg(RGBAQ, rgba(1, 0, 0, 0x80));
    let pts = [(83, 77), (3, 5), (150, 9), (160, 140), (7, 150), (3, 5)];
    for (x, y) in pts {
        g.write_reg(XYZ2, x as u64 | (y as u64) << 16);
    }
    let mut n = 0;
    for y in 0..16 {
        for x in 0..16 {
            let v = fb(&g, x, y) & 0xFF;
            assert!(v <= 1, "overlap at {x},{y}");
            n += v;
        }
    }
    assert!(n > 50);
}

#[test]
fn triangle_top_left_rule() {
    let mut g = new_gs();
    g.write_reg(PRIM, PRIM_TRIANGLE as u64);
    g.write_reg(RGBAQ, rgba(1, 0, 0, 0));
    for (x, y) in [(0, 0), (4, 0), (0, 4)] {
        g.write_reg(XYZ2, xyz(x, y, 0));
    }
    assert_eq!(count_set(&g, 8, 8), 10);
    assert_ne!(fb(&g, 0, 0), 0);
    assert_eq!(fb(&g, 4, 0), 0);
    assert_eq!(fb(&g, 2, 2), 0, "the bottom-right edge is not filled");
    assert_ne!(fb(&g, 1, 2), 0);
}

#[test]
fn gouraud_and_flat_shading() {
    let mut g = new_gs();
    g.write_reg(PRIM, PRIM_TRIANGLE as u64 | IIP);
    g.write_reg(RGBAQ, rgba(255, 0, 0, 0x80));
    g.write_reg(XYZ2, xyz(0, 0, 0));
    g.write_reg(RGBAQ, rgba(0, 255, 0, 0x80));
    g.write_reg(XYZ2, xyz(32, 0, 0));
    g.write_reg(RGBAQ, rgba(0, 0, 255, 0x80));
    g.write_reg(XYZ2, xyz(0, 32, 0));
    assert_eq!(rgb(fb(&g, 0, 0)), [255, 0, 0, 0x80]);
    assert_eq!(rgb(fb(&g, 16, 0)), [127, 127, 0, 0x80]);
    assert_eq!(rgb(fb(&g, 8, 8)), [127, 63, 63, 0x80]);
    // Flat: the last vertex's colour everywhere.
    let mut g = new_gs();
    g.write_reg(PRIM, PRIM_TRIANGLE as u64);
    g.write_reg(RGBAQ, rgba(255, 0, 0, 0x80));
    g.write_reg(XYZ2, xyz(0, 0, 0));
    g.write_reg(RGBAQ, rgba(0, 255, 0, 0x80));
    g.write_reg(XYZ2, xyz(32, 0, 0));
    g.write_reg(RGBAQ, rgba(0, 0, 255, 0x80));
    g.write_reg(XYZ2, xyz(0, 32, 0));
    assert_eq!(rgb(fb(&g, 0, 0)), [0, 0, 255, 0x80]);
    assert_eq!(rgb(fb(&g, 10, 5)), [0, 0, 255, 0x80]);
}

#[test]
fn points_lines_and_strips() {
    let mut g = new_gs();
    g.write_reg(PRIM, PRIM_POINT as u64);
    g.write_reg(RGBAQ, rgba(3, 0, 0, 0));
    g.write_reg(XYZ2, xyz(5, 6, 0));
    assert_eq!(count_set(&g, 64, 64), 1);
    assert_eq!(fb(&g, 5, 6), 3);

    let mut g = new_gs();
    g.write_reg(PRIM, PRIM_LINE as u64);
    g.write_reg(RGBAQ, rgba(3, 0, 0, 0));
    g.write_reg(XYZ2, xyz(0, 2, 0));
    g.write_reg(XYZ2, xyz(6, 2, 0));
    assert_eq!(count_set(&g, 64, 64), 6, "half-open: last pixel left out");
    assert_eq!(fb(&g, 6, 2), 0);
    // Steep line, y-major.
    let mut g = new_gs();
    g.write_reg(PRIM, PRIM_LINE as u64);
    g.write_reg(RGBAQ, rgba(3, 0, 0, 0));
    g.write_reg(XYZ2, xyz(0, 0, 0));
    g.write_reg(XYZ2, xyz(2, 8, 0));
    assert_eq!(count_set(&g, 64, 64), 8);
    assert_ne!(fb(&g, 1, 4), 0);

    // Line strip: joints drawn once (additive blending would show 2).
    let mut g = new_gs();
    additive(&mut g);
    g.write_reg(PRIM, PRIM_LINE_STRIP as u64 | ABE);
    g.write_reg(RGBAQ, rgba(1, 0, 0, 0x80));
    for (x, y) in [(0, 0), (5, 0), (5, 5), (0, 5)] {
        g.write_reg(XYZ2, xyz(x, y, 0));
    }
    assert_eq!(count_set(&g, 64, 64), 15);
    for y in 0..8 {
        for x in 0..8 {
            assert!(fb(&g, x, y) & 0xFF <= 1);
        }
    }

    // Strips and fans: primitive counts; XYZ3 queues without drawing.
    let mut g = new_gs();
    g.prim_log = Some(Vec::new());
    g.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64);
    for (x, y) in [(0, 0), (8, 0), (0, 8), (8, 8)] {
        g.write_reg(XYZ2, xyz(x, y, 0));
    }
    assert_eq!(g.prim_log.as_ref().unwrap().len(), 2);
    g.write_reg(PRIM, PRIM_TRIANGLE_FAN as u64);
    for (x, y) in [(20, 20), (30, 20), (30, 30), (20, 30), (15, 25)] {
        g.write_reg(XYZ2, xyz(x, y, 0));
    }
    let log = g.prim_log.as_ref().unwrap();
    assert_eq!(log.len(), 5);
    assert_eq!(log[4].v[0].x, 20 * 16, "fans keep their first vertex");
    g.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64);
    g.write_reg(XYZ3, xyz(40, 40, 0));
    g.write_reg(XYZ3, xyz(50, 40, 0));
    g.write_reg(XYZ3, xyz(40, 50, 0));
    assert_eq!(g.prim_log.as_ref().unwrap().len(), 5);
    g.write_reg(XYZ2, xyz(50, 50, 0));
    assert_eq!(g.prim_log.as_ref().unwrap().len(), 6);
}

#[test]
fn scissor_and_scanmsk() {
    let mut g = new_gs();
    g.write_reg(SCISSOR_1, scissor(2, 5, 1, 3));
    sprite(&mut g, 0, 0, 16, 16, rgba(1, 0, 0, 0), 0);
    assert_eq!(count_set(&g, 64, 64), 4 * 3);
    assert_ne!(fb(&g, 5, 3), 0);
    assert_eq!(fb(&g, 6, 3), 0);
    for (msk, skip) in [(2u64, 1u32), (3, 0)] {
        let mut g = new_gs();
        g.write_reg(SCANMSK, msk);
        sprite(&mut g, 0, 0, 1, 4, rgba(1, 0, 0, 0), 0);
        for y in 0..4 {
            assert_eq!(fb(&g, 0, y) != 0, y & 1 != skip, "SCANMSK {msk} line {y}");
        }
    }
}

// ---------------------------------------------------------- pixel tests

fn one_pixel(g: &mut Gs, c: u64, flags: u64) {
    sprite(g, 0, 0, 1, 1, c, flags);
}

#[test]
fn alpha_blend_every_selector_combination() {
    let (cs, as_, cd, ad, fix) = (200i32, 0x40i32, 60i32, 0x90i32, 0x30i32);
    for a in 0..3u64 {
        for b in 0..3u64 {
            for c in 0..3u64 {
                for d in 0..3u64 {
                    let mut g = new_gs();
                    g.write_reg(COLCLAMP, 1);
                    write_pixel(
                        &mut g.mem,
                        PSMCT32,
                        0,
                        1,
                        0,
                        0,
                        (cd as u32) | (ad as u32) << 24,
                    );
                    g.write_reg(ALPHA_1, a | b << 2 | c << 4 | d << 6 | (fix as u64) << 32);
                    one_pixel(&mut g, rgba(cs as u64, 0, 0, as_ as u64), ABE);
                    let col = |s: u64| [cs, cd, 0][s as usize];
                    let mul = [as_, ad, fix][c as usize];
                    let want =
                        (((col(a) - col(b)) * mul).div_euclid(128) + col(d)).clamp(0, 255) as u32;
                    let got = fb(&g, 0, 0);
                    assert_eq!(got & 0xFF, want, "A{a} B{b} C{c} D{d}");
                    assert_eq!(got >> 24, as_ as u32, "alpha is As");
                }
            }
        }
    }
}

#[test]
fn colclamp_clamps_or_wraps() {
    for (clamp, want) in [(1, 255), (0, 300 & 0xFF)] {
        let mut g = new_gs();
        additive(&mut g);
        g.write_reg(COLCLAMP, clamp);
        write_pixel(&mut g.mem, PSMCT32, 0, 1, 0, 0, 100);
        one_pixel(&mut g, rgba(200, 0, 0, 0x80), ABE);
        assert_eq!(fb(&g, 0, 0) & 0xFF, want);
    }
    // Below zero.
    let mut g = new_gs();
    g.write_reg(ALPHA_1, 1 << 2 | 2 << 4 | 2 << 6 | 0x80 << 32); // (Cs - Cd) * FIX
    write_pixel(&mut g.mem, PSMCT32, 0, 1, 0, 0, 100);
    one_pixel(&mut g, rgba(50, 0, 0, 0x80), ABE);
    assert_eq!(fb(&g, 0, 0) & 0xFF, ((-50i32) & 0xFF) as u32);
}

#[test]
fn pabe_and_fba() {
    for (a, blended) in [(0x7F, false), (0x80, true)] {
        let mut g = new_gs();
        additive(&mut g);
        g.write_reg(COLCLAMP, 1);
        g.write_reg(PABE, 1);
        write_pixel(&mut g.mem, PSMCT32, 0, 1, 0, 0, 10);
        one_pixel(&mut g, rgba(20, 0, 0, a), ABE);
        assert_eq!(fb(&g, 0, 0) & 0xFF, if blended { 30 } else { 20 });
    }
    let mut g = new_gs();
    g.write_reg(FBA_1, 1);
    one_pixel(&mut g, rgba(1, 2, 3, 0x10), 0);
    assert_eq!(fb(&g, 0, 0) >> 24, 0x90);
    // 16-bit: FBA sets the A bit.
    let mut g = new_gs();
    g.write_reg(FRAME_1, frame(0, 1, PSMCT16, 0));
    g.write_reg(FBA_1, 1);
    one_pixel(&mut g, rgba(0xF8, 0, 0, 0), 0);
    assert_eq!(read_pixel(&g.mem, PSMCT16, 0, 1, 0, 0), 0x801F);
}

fn z_at(g: &Gs, psm: u32, x: u32, y: u32) -> u32 {
    read_pixel(&g.mem, psm, ZBP as u32 * 32, 1, x, y)
}

#[test]
fn alpha_test_methods_and_fail_modes() {
    let want = [false, true, false, true, true, true, false, false];
    for (atst, &pass) in want.iter().enumerate() {
        let mut g = new_gs();
        g.write_reg(TEST_1, TEST_Z_ALWAYS | 1 | (atst as u64) << 1 | 0x50 << 4);
        one_pixel(&mut g, rgba(1, 0, 0, 0x50), 0);
        assert_eq!(fb(&g, 0, 0) != 0, pass, "ATST {atst}");
    }
    // AFAIL with ATST = NEVER: (frame rgb, frame alpha, z) written.
    let cases = [
        (0, false, false, false),
        (1, true, true, false),
        (2, false, false, true),
        (3, true, false, false),
    ];
    for (afail, w_rgb, w_a, w_z) in cases {
        let mut g = new_gs();
        g.write_reg(ZBUF_1, ZBP);
        g.write_reg(TEST_1, TEST_Z_ALWAYS | 1 | afail << 12);
        write_pixel(&mut g.mem, PSMCT32, 0, 1, 0, 0, 0x7700_0000);
        g.write_reg(PRIM, PRIM_SPRITE as u64);
        g.write_reg(RGBAQ, rgba(9, 0, 0, 0x33));
        g.write_reg(XYZ2, xyz(0, 0, 0));
        g.write_reg(XYZ2, xyz(1, 1, 1234));
        let p = fb(&g, 0, 0);
        assert_eq!(p & 0xFF == 9, w_rgb, "AFAIL {afail} rgb");
        assert_eq!(p >> 24 == 0x33, w_a, "AFAIL {afail} alpha");
        assert_eq!(z_at(&g, PSMZ32, 0, 0) == 1234, w_z, "AFAIL {afail} z");
    }
}

#[test]
fn depth_test_modes_mask_and_formats() {
    let draw = |g: &mut Gs, z: u32| {
        g.write_reg(PRIM, PRIM_SPRITE as u64);
        g.write_reg(RGBAQ, rgba(z as u64 & 0xFF, 1, 0, 0));
        g.write_reg(XYZ2, xyz(0, 0, z));
        g.write_reg(XYZ2, xyz(1, 1, z));
    };
    for (ztst, z, pass) in [
        (0, 2000, false),
        (1, 0, true),
        (2, 1000, true),
        (2, 999, false),
        (3, 1000, false),
        (3, 1001, true),
    ] {
        let mut g = new_gs();
        g.write_reg(ZBUF_1, ZBP);
        g.write_reg(TEST_1, 1 << 16 | ztst << 17);
        write_pixel(&mut g.mem, PSMZ32, ZBP as u32 * 32, 1, 0, 0, 1000);
        draw(&mut g, z);
        assert_eq!(fb(&g, 0, 0) != 0, pass, "ZTST {ztst} z {z}");
        assert_eq!(z_at(&g, PSMZ32, 0, 0), if pass { z } else { 1000 });
    }
    // ZMSK: tested but not written.
    let mut g = new_gs();
    g.write_reg(ZBUF_1, ZBP | 1 << 32);
    g.write_reg(TEST_1, 1 << 16 | 2 << 17);
    draw(&mut g, 55);
    assert_ne!(fb(&g, 0, 0), 0);
    assert_eq!(z_at(&g, PSMZ32, 0, 0), 0);
    // Z24 saturates and keeps the word's top byte; Z16 saturates.
    let mut g = new_gs();
    g.write_reg(ZBUF_1, ZBP | 1 << 24);
    write_pixel(&mut g.mem, PSMZ32, ZBP as u32 * 32, 1, 0, 0, 0xAB00_0000);
    draw(&mut g, 0x0123_4567);
    assert_eq!(z_at(&g, PSMZ32, 0, 0), 0xABFF_FFFF);
    let mut g = new_gs();
    g.write_reg(ZBUF_1, ZBP | 2 << 24);
    draw(&mut g, 0x12345);
    assert_eq!(z_at(&g, PSMZ16, 0, 0), 0xFFFF);
    let mut g = new_gs();
    g.write_reg(ZBUF_1, ZBP | 0xA << 24);
    draw(&mut g, 0x1234);
    assert_eq!(z_at(&g, PSMZ16S, 0, 0), 0x1234);
    // Z interpolated across a triangle.
    let mut g = new_gs();
    g.write_reg(ZBUF_1, ZBP);
    g.write_reg(PRIM, PRIM_TRIANGLE as u64);
    g.write_reg(XYZ2, xyz(0, 0, 0));
    g.write_reg(XYZ2, xyz(16, 0, 0xFFFF_FFFF));
    g.write_reg(XYZ2, xyz(0, 16, 0));
    assert_eq!(z_at(&g, PSMZ32, 8, 0), 0x7FFF_FFFF);
}

#[test]
fn destination_alpha_test() {
    for (psm, abit, set) in [
        (PSMCT32, 0x8000_0000u32, true),
        (PSMCT32, 0, false),
        (PSMCT16, 0x8000, true),
        (PSMCT16, 0, false),
    ] {
        for datm in [false, true] {
            let mut g = new_gs();
            g.write_reg(FRAME_1, frame(0, 1, psm, 0));
            g.write_reg(TEST_1, TEST_Z_ALWAYS | 1 << 14 | (datm as u64) << 15);
            write_pixel(&mut g.mem, psm, 0, 1, 0, 0, abit);
            one_pixel(&mut g, rgba(0xFF, 0, 0, 0), 0);
            let drawn = read_pixel(&g.mem, psm, 0, 1, 0, 0) & 0x1F != 0;
            assert_eq!(drawn, set == datm, "psm {psm} A {set} DATM {datm}");
        }
    }
}

#[test]
fn fog_mixes_toward_fogcol() {
    for (f, want) in [
        (0u64, (255 * 100) >> 8),
        (255, (255 * 200) >> 8),
        (128, (128 * 200 + 127 * 100) >> 8),
    ] {
        let mut g = new_gs();
        g.write_reg(FOGCOL, 100);
        g.write_reg(PRIM, PRIM_SPRITE as u64 | FGE);
        g.write_reg(RGBAQ, rgba(200, 0, 0, 0));
        g.write_reg(XYZF2, xyz(0, 0, 0) | f << 56);
        g.write_reg(XYZF2, xyz(1, 1, 0) | f << 56);
        assert_eq!(fb(&g, 0, 0) & 0xFF, want, "F {f}");
    }
    // XYZ2 takes F from the FOG register.
    let mut g = new_gs();
    g.write_reg(FOG, 255 << 56);
    g.write_reg(PRIM, PRIM_POINT as u64 | FGE);
    g.write_reg(RGBAQ, rgba(200, 0, 0, 0));
    g.write_reg(XYZ2, xyz(0, 0, 0));
    assert_eq!(fb(&g, 0, 0) & 0xFF, (255 * 200) >> 8);
}

#[test]
fn dithering_on_16_bit_frames() {
    let dimx = 3u64 | 4 << 4; // (0,0) = +3, (1,0) = -4
    for (dthe, w0, w1) in [(1u64, 1, 0), (0, 0, 1)] {
        let mut g = new_gs();
        g.write_reg(FRAME_1, frame(0, 1, PSMCT16, 0));
        g.write_reg(DIMX, dimx);
        g.write_reg(DTHE, dthe);
        g.write_reg(COLCLAMP, 1);
        sprite(&mut g, 0, 0, 1, 1, rgba(5, 0, 0, 0), 0);
        sprite(&mut g, 1, 0, 2, 1, rgba(10, 0, 0, 0), 0);
        assert_eq!(
            read_pixel(&g.mem, PSMCT16, 0, 1, 0, 0) & 0x1F,
            w0,
            "DTHE {dthe}"
        );
        assert_eq!(
            read_pixel(&g.mem, PSMCT16, 0, 1, 1, 0) & 0x1F,
            w1,
            "DTHE {dthe}"
        );
    }
}

#[test]
fn fbmsk_keeps_masked_bits() {
    let mut g = new_gs();
    g.write_reg(FRAME_1, frame(0, 1, PSMCT32, 0xFF00_FF00));
    write_pixel(&mut g.mem, PSMCT32, 0, 1, 0, 0, 0x1122_3344);
    one_pixel(&mut g, rgba(0xDD, 0xCC, 0xBB, 0xAA), 0);
    assert_eq!(fb(&g, 0, 0), 0x11BB_33DD);
    // 16-bit: the mask's top bits per channel.
    let mut g = new_gs();
    g.write_reg(FRAME_1, frame(0, 1, PSMCT16, 0x8000_00F8));
    write_pixel(&mut g.mem, PSMCT16, 0, 1, 0, 0, 0x801F);
    one_pixel(&mut g, rgba(0, 0xF8, 0, 0), 0);
    assert_eq!(read_pixel(&g.mem, PSMCT16, 0, 1, 0, 0), 0x801F | 0x1F << 5);
    // 24-bit frames keep the word's top byte.
    let mut g = new_gs();
    g.write_reg(FRAME_1, frame(0, 1, PSMCT24, 0));
    write_pixel(&mut g.mem, PSMCT32, 0, 1, 0, 0, 0x5500_0000);
    one_pixel(&mut g, rgba(1, 2, 3, 0x80), 0);
    assert_eq!(fb(&g, 0, 0), 0x5503_0201);
}

// ------------------------------------------------------------- textures

const TB: u32 = 0x400;

fn tex_sprite(g: &mut Gs, w: i32, h: i32, color: u64, flags: u64) {
    g.write_reg(PRIM, PRIM_SPRITE as u64 | TME | FST | flags);
    g.write_reg(RGBAQ, color);
    g.write_reg(UV, 0);
    g.write_reg(XYZ2, xyz(0, 0, 0));
    g.write_reg(UV, (w as u64 * 16) | (h as u64 * 16) << 16);
    g.write_reg(XYZ2, xyz(w, h, 0));
}

fn texels_4x4() -> Vec<u32> {
    (0..16)
        .map(|i| 0x8000_0000 | (i * 16) | (255 - i * 16) << 8 | i << 16)
        .collect()
}

#[test]
fn decal_copies_texels_and_wraps() {
    let mut g = new_gs();
    let t = texels_4x4();
    upload(&mut g, TB, 1, PSMCT32, 4, 4, &t);
    g.write_reg(TEX0_1, tex0(TB as u64, 1, PSMCT32, 2, 2, true, 1));
    tex_sprite(&mut g, 4, 4, rgba(0, 0, 0, 0), 0);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(fb(&g, x, y), t[(y * 4 + x) as usize]);
        }
    }
    // REPEAT tiles an 8x8 sprite; CLAMP repeats the edge texel.
    tex_sprite(&mut g, 8, 8, 0, 0);
    assert_eq!(fb(&g, 5, 6), t[2 * 4 + 1]);
    g.write_reg(CLAMP_1, 1 | 1 << 2);
    tex_sprite(&mut g, 8, 8, 0, 0);
    assert_eq!(fb(&g, 5, 6), t[3 * 4 + 3]);
}

#[test]
fn texture_functions() {
    let run = |texel: u32, color: u64, tfx: u64, tcc: bool| -> [u32; 4] {
        let mut g = new_gs();
        g.write_reg(COLCLAMP, 1);
        upload(&mut g, TB, 1, PSMCT32, 1, 1, &[texel]);
        g.write_reg(TEX0_1, tex0(TB as u64, 1, PSMCT32, 0, 0, tcc, tfx));
        tex_sprite(&mut g, 1, 1, color, 0);
        rgb(fb(&g, 0, 0))
    };
    let t = 0x40C8_8064; // R 0x64 G 0x80 B 0xC8 A 0x40
    // MODULATE: Cv = Ct * Cf >> 7.
    assert_eq!(
        run(t, rgba(0x80, 0x40, 0xFF, 0x80), 0, true),
        [0x64, 0x40, 255, 0x40]
    );
    assert_eq!(
        run(t, rgba(0x80, 0x40, 0xFF, 0x22), 0, false),
        [0x64, 0x40, 255, 0x22]
    );
    // DECAL
    assert_eq!(
        run(t, rgba(1, 2, 3, 0x22), 1, true),
        [0x64, 0x80, 0xC8, 0x40]
    );
    assert_eq!(
        run(t, rgba(1, 2, 3, 0x22), 1, false),
        [0x64, 0x80, 0xC8, 0x22]
    );
    // HIGHLIGHT: Cv = Ct * Cf >> 7 + Af; Av = At + Af.
    assert_eq!(
        run(t, rgba(0x80, 0x80, 0x80, 0x20), 2, true),
        [0x84, 0xA0, 0xE8, 0x60]
    );
    assert_eq!(
        run(t, rgba(0x80, 0x80, 0x80, 0x20), 2, false),
        [0x84, 0xA0, 0xE8, 0x20]
    );
    // HIGHLIGHT2: Av = At.
    assert_eq!(
        run(t, rgba(0x80, 0x80, 0x80, 0x20), 3, true),
        [0x84, 0xA0, 0xE8, 0x40]
    );
    assert_eq!(
        run(t, rgba(0x80, 0x80, 0x80, 0x20), 3, false),
        [0x84, 0xA0, 0xE8, 0x20]
    );
}

#[test]
fn texa_expands_16_and_24_bit_texels() {
    let texa = Texa {
        ta0: 0x11,
        aem: false,
        ta1: 0x99,
    };
    assert_eq!(tex::expand16(0x801F, &texa), 0x9900_00F8);
    assert_eq!(tex::expand16(0x7C00, &texa), 0x11F8_0000);
    assert_eq!(tex::expand16(0x0000, &texa), 0x1100_0000);
    let aem = Texa { aem: true, ..texa };
    assert_eq!(tex::expand16(0x0000, &aem), 0);
    assert_eq!(tex::expand16(0x8000, &aem), 0x9900_0000);
    assert_eq!(tex::expand24(0x00_0000, &aem), 0);
    assert_eq!(tex::expand24(0x01_0000, &aem), 0x1101_0000);
    assert_eq!(tex::expand24(0x00_0000, &texa), 0x1100_0000);
    // Through the pipeline: a CT24 texture.
    let mut g = new_gs();
    g.write_reg(TEXA, 0x42 | 0x77 << 32);
    upload(&mut g, TB, 1, PSMCT24, 1, 1, &[0x00AB_CDEF]);
    g.write_reg(TEX0_1, tex0(TB as u64, 1, PSMCT24, 0, 0, true, 1));
    tex_sprite(&mut g, 1, 1, 0, 0);
    assert_eq!(fb(&g, 0, 0), 0x42AB_CDEF);
    // And a CT16 one.
    let mut g = new_gs();
    g.write_reg(TEXA, 0x42 | 0x77 << 32);
    upload(&mut g, TB, 1, PSMCT16, 1, 1, &[0x8001]);
    g.write_reg(TEX0_1, tex0(TB as u64, 1, PSMCT16, 0, 0, true, 1));
    tex_sprite(&mut g, 1, 1, 0, 0);
    assert_eq!(fb(&g, 0, 0), 0x7700_0008);
}

const CB: u32 = 0x800;

#[test]
fn clut_csm1_t8_swaps_entry_bits_3_and_4() {
    let mut g = new_gs();
    for p in 0..256 {
        write_pixel(
            &mut g.mem,
            PSMCT32,
            CB,
            1,
            p & 15,
            p >> 4,
            0x0101_0000 * (p & 1) + p,
        );
    }
    g.write_reg(
        TEX0_1,
        tex0(TB as u64, 2, PSMT8, 0, 0, true, 1) | clut_fields(CB as u64, PSMCT32, false, 0, 1),
    );
    let texa = Texa::default();
    let e = |i| tex::clut_lookup(&g.clut, PSMCT32, 0, i, &texa) & 0xFF;
    assert_eq!(e(0), 0);
    assert_eq!(e(7), 7);
    assert_eq!(e(8), 16);
    assert_eq!(e(16), 8);
    assert_eq!(e(0x18), 0x18);
    assert_eq!(e(0x2B), 0x33);
    // High halves live in the second half of the buffer.
    assert_eq!(g.clut[256 + 1], 0x0101);
    // A T8 texel through it.
    write_pixel(&mut g.mem, PSMT8, TB, 2, 0, 0, 8);
    tex_sprite(&mut g, 1, 1, 0, 0);
    assert_eq!(fb(&g, 0, 0), 16);
}

#[test]
fn clut_t4_ct16_with_csa() {
    let mut g = new_gs();
    for i in 0..16 {
        write_pixel(&mut g.mem, PSMCT16, CB, 1, i & 7, i >> 3, 0x100 + i);
    }
    g.write_reg(
        TEX0_1,
        tex0(TB as u64, 2, PSMT4, 0, 0, true, 1) | clut_fields(CB as u64, PSMCT16, false, 2, 1),
    );
    for i in 0..16 {
        assert_eq!(g.clut[32 + i], 0x100 + i as u16);
    }
    assert_eq!(g.clut[0], 0);
    // T4 texel 5 -> entry 2*16+5 = 0x105: R 5<<3, G 8<<3, alpha TA0.
    write_pixel(&mut g.mem, PSMT4, TB, 2, 0, 0, 5);
    g.write_reg(TEXA, 0x80);
    tex_sprite(&mut g, 1, 1, 0, 0);
    assert_eq!(fb(&g, 0, 0), 0x8000_4028);
    // T4HH reads the same CLUT from the top nibble of a CT32 word.
    let mut g2 = new_gs();
    g2.mem.copy_from_slice(&g.mem);
    write_pixel(&mut g2.mem, PSMT4HH, TB, 1, 0, 0, 3);
    g2.write_reg(
        TEX0_1,
        tex0(TB as u64, 1, PSMT4HH, 0, 0, true, 1) | clut_fields(CB as u64, PSMCT16, false, 2, 1),
    );
    tex_sprite(&mut g2, 1, 1, 0, 0);
    assert_eq!(fb(&g2, 0, 0) & 0xFF, 3 << 3);
}

#[test]
fn clut_csm2_reads_one_row() {
    let mut g = new_gs();
    for i in 0..16 {
        write_pixel(&mut g.mem, PSMCT16, CB, 2, 16 + i, 3, 0x200 + i);
    }
    g.write_reg(TEXCLUT, 2 | 1 << 6 | 3 << 12);
    g.write_reg(
        TEX0_1,
        tex0(TB as u64, 2, PSMT4, 0, 0, true, 1) | clut_fields(CB as u64, PSMCT16, true, 0, 1),
    );
    for i in 0..16 {
        assert_eq!(g.clut[i], 0x200 + i as u16);
    }
}

#[test]
fn cld_load_conditions() {
    let fields = |cld| {
        tex0(TB as u64, 2, PSMT4, 0, 0, true, 1) | clut_fields(CB as u64, PSMCT16, false, 0, cld)
    };
    let mut g = new_gs();
    write_pixel(&mut g.mem, PSMCT16, CB, 1, 0, 0, 0x1111);
    g.write_reg(TEX0_1, fields(0));
    assert_eq!(g.clut[0], 0, "CLD 0 never loads");
    g.write_reg(TEX0_1, fields(4));
    assert_eq!(g.clut[0], 0x1111, "CLD 4 loads when CBP differs from CBP0");
    assert_eq!(g.cbp0, CB);
    write_pixel(&mut g.mem, PSMCT16, CB, 1, 0, 0, 0x2222);
    g.write_reg(TEX0_1, fields(4));
    assert_eq!(g.clut[0], 0x1111, "same CBP: no reload");
    g.write_reg(TEX0_1, fields(5));
    assert_eq!(g.clut[0], 0x2222, "CLD 5 compares with CBP1");
    assert_eq!(g.cbp1, CB);
    write_pixel(&mut g.mem, PSMCT16, CB, 1, 0, 0, 0x3333);
    g.write_reg(TEX0_1, fields(2));
    assert_eq!(g.clut[0], 0x3333, "CLD 2 always loads");
    // TEX2 carries CLD too, and only replaces the PSM / CLUT fields.
    write_pixel(&mut g.mem, PSMCT16, CB, 1, 0, 0, 0x4444);
    g.write_reg(TEX2_1, fields(1) & !0x3FFF);
    assert_eq!(g.clut[0], 0x4444);
    assert_eq!(Tex0::from(g.regs[TEX0_1 as usize]).tbp0, TB);
    // Non-indexed formats never load.
    write_pixel(&mut g.mem, PSMCT16, CB, 1, 0, 0, 0x5555);
    g.write_reg(
        TEX0_1,
        tex0(TB as u64, 1, PSMCT32, 0, 0, true, 1) | clut_fields(CB as u64, PSMCT16, false, 0, 1),
    );
    assert_eq!(g.clut[0], 0x4444);
}

#[test]
fn wrap_modes() {
    assert_eq!(tex::wrap(17, 0, 16, 0, 0), 1);
    assert_eq!(tex::wrap(-1, 0, 16, 0, 0), 15);
    assert_eq!(tex::wrap(17, 1, 16, 0, 0), 15);
    assert_eq!(tex::wrap(-3, 1, 16, 0, 0), 0);
    assert_eq!(tex::wrap(20, 2, 16, 4, 10), 10);
    assert_eq!(tex::wrap(-5, 2, 16, 4, 10), 4);
    assert_eq!(tex::wrap(7, 2, 16, 4, 10), 7);
    assert_eq!(tex::wrap(13, 3, 16, 0b0011, 0b1000), 9);
    assert_eq!(tex::wrap(-2, 3, 16, 0b0011, 0b0100), 6);
    // REGION_REPEAT through the pipeline: U = (u & 1) | 2.
    let mut g = new_gs();
    let t = texels_4x4();
    upload(&mut g, TB, 1, PSMCT32, 4, 4, &t);
    g.write_reg(TEX0_1, tex0(TB as u64, 1, PSMCT32, 2, 2, true, 1));
    g.write_reg(CLAMP_1, 3 | 1 << 4 | 2 << 14);
    tex_sprite(&mut g, 4, 1, 0, 0);
    let row: Vec<u32> = (0..4).map(|x| fb(&g, x, 0)).collect();
    assert_eq!(row, vec![t[2], t[3], t[2], t[3]]);
}

#[test]
fn bilinear_filtering() {
    let mut g = new_gs();
    upload(&mut g, TB, 1, PSMCT32, 4, 1, &[0, 0xFF, 0x80, 0x80]);
    g.write_reg(TEX0_1, tex0(TB as u64, 1, PSMCT32, 2, 0, true, 1));
    g.write_reg(CLAMP_1, 1 | 1 << 2);
    g.write_reg(TEX1_1, 1 | 1 << 5); // LCM = 1, K = 0: magnify, MMAG linear
    g.write_reg(PRIM, PRIM_SPRITE as u64 | TME | FST);
    g.write_reg(RGBAQ, 0);
    for (u, want) in [(16u64, 127u32), (24, 255), (12, 63), (8, 0)] {
        g.write_reg(UV, u | 8 << 16);
        g.write_reg(XYZ2, xyz(0, 0, 0));
        g.write_reg(XYZ2, xyz(1, 1, 0));
        assert_eq!(fb(&g, 0, 0) & 0xFF, want, "u {u}");
    }
}

#[test]
fn stq_divides_by_q() {
    let t = texels_4x4();
    let draw = |s: f32, tt: f32, q: f32| {
        let mut g = new_gs();
        upload(&mut g, TB, 1, PSMCT32, 4, 4, &t);
        g.write_reg(TEX0_1, tex0(TB as u64, 1, PSMCT32, 2, 2, true, 1));
        g.write_reg(TEX1_1, 1);
        g.write_reg(PRIM, PRIM_SPRITE as u64 | TME);
        g.write_reg(ST, s.to_bits() as u64 | (tt.to_bits() as u64) << 32);
        g.write_reg(RGBAQ, (q.to_bits() as u64) << 32);
        g.write_reg(XYZ2, xyz(0, 0, 0));
        g.write_reg(XYZ2, xyz(1, 1, 0));
        fb(&g, 0, 0)
    };
    assert_eq!(draw(0.5, 0.25, 1.0), t[4 + 2]);
    assert_eq!(draw(0.25, 0.125, 0.5), t[4 + 2]);
    assert_eq!(draw(0.75, 0.75, 1.0), t[12 + 3]);
    // Perspective across a triangle: S and Q interpolate, then divide.
    let mut g = new_gs();
    upload(&mut g, TB, 1, PSMCT32, 4, 4, &t);
    g.write_reg(TEX0_1, tex0(TB as u64, 1, PSMCT32, 2, 2, true, 1));
    g.write_reg(TEX1_1, 1);
    g.write_reg(PRIM, PRIM_TRIANGLE as u64 | TME);
    for (x, y, s, q) in [
        (0, 0, 0.0f32, 1.0f32),
        (32, 0, 0.25, 0.25),
        (0, 32, 0.0, 1.0),
    ] {
        g.write_reg(ST, s.to_bits() as u64);
        g.write_reg(RGBAQ, (q.to_bits() as u64) << 32);
        g.write_reg(XYZ2, xyz(x, y, 0));
    }
    // x = 24: S = 0.1875, Q = 0.4375 -> S/Q * 4 texels = 1.71 -> texel 1
    // (an affine S/Q, 0.75 of the way to 1.0, would give texel 3).
    assert_eq!(fb(&g, 24, 0), t[1]);
    // x = 16: S/Q = 0.2 -> 0.8 texels -> texel 0.
    assert_eq!(fb(&g, 16, 0), t[0]);
}

#[test]
fn lod_picks_mipmap_levels() {
    let mut g = new_gs();
    let (l0, l1, l2) = (TB, TB + 0x20, TB + 0x40);
    upload(&mut g, l0, 1, PSMCT32, 4, 4, &[0x8000_00FF; 16]);
    upload(&mut g, l1, 1, PSMCT32, 2, 2, &[0x8000_FF00; 4]);
    upload(&mut g, l2, 1, PSMCT32, 1, 1, &[0x80FF_0000]);
    g.write_reg(TEX0_1, tex0(l0 as u64, 1, PSMCT32, 2, 2, true, 1));
    g.write_reg(MIPTBP1_1, l1 as u64 | 1 << 14 | (l2 as u64) << 20 | 1 << 34);
    let run = |g: &mut Gs, mmin: u64, k: i64| {
        g.write_reg(TEX1_1, 1 | 2 << 2 | mmin << 6 | ((k as u64) & 0xFFF) << 32);
        tex_sprite(g, 1, 1, 0, 0);
        fb(g, 0, 0) & 0xFF_FFFF
    };
    assert_eq!(run(&mut g, 2, 0), 0x0000FF, "LOD 0 magnifies: level 0");
    assert_eq!(run(&mut g, 2, -16), 0x0000FF);
    assert_eq!(run(&mut g, 2, 16), 0x00FF00, "LOD 1");
    assert_eq!(run(&mut g, 2, 9), 0x00FF00, "LOD 0.56 rounds to level 1");
    assert_eq!(run(&mut g, 2, 40), 0xFF0000, "clamped to MXL 2");
    assert_eq!(
        run(&mut g, 0, 40),
        0x0000FF,
        "MMIN NEAREST stays on level 0"
    );
    assert_eq!(
        run(&mut g, 3, 8),
        0x007F7F,
        "levels 0 and 1 blended half way"
    );
    // MTBA: level 1 follows level 0 automatically (4x4 CT32 = 64 bytes,
    // rounded up to one block).
    g.write_reg(MIPTBP1_1, 0);
    g.write_reg(TEX1_1, 1 | 1 << 2 | 2 << 6 | 1 << 9 | 16 << 32);
    upload(&mut g, l0 + 1, 1, PSMCT32, 2, 2, &[0x8012_3456; 4]);
    tex_sprite(&mut g, 1, 1, 0, 0);
    assert_eq!(fb(&g, 0, 0) & 0xFF_FFFF, 0x12_3456);
}

#[test]
fn lod_formula() {
    assert_eq!(tex::log2_recip_q(1.0), 0);
    assert_eq!(tex::log2_recip_q(0.5), 16);
    assert_eq!(tex::log2_recip_q(0.25), 32);
    assert_eq!(tex::log2_recip_q(2.0), -16);
    assert_eq!(tex::log2_recip_q(-0.5), 16);
    let t1 = Tex1 {
        l: 1,
        k: 5,
        ..Default::default()
    };
    assert_eq!(tex::lod(&t1, 0.5), (16 << 1) + 5);
    assert_eq!(tex::lod(&Tex1 { lcm: true, ..t1 }, 0.5), 5);
    assert_eq!(Tex1::from(0xFF0u64 << 32).k, -16, "K is signed 7.4");
}

// --------------------------------------------------- events / privileged

#[test]
fn signal_finish_label_csr_and_imr() {
    let mut g = Gs::new();
    assert!(!g.irq());
    g.write_reg(SIGNAL, 0x1234 | 0xFFFF << 32);
    assert_eq!(g.priv_read(P_SIGLBLID) & 0xFFFF_FFFF, 0x1234);
    assert_ne!(g.priv_read(P_CSR) & CSR_SIGNAL, 0);
    assert!(!g.irq(), "masked after reset");
    g.priv_write(P_IMR, IMR_RESET & !(1 << 8));
    assert!(g.irq());
    // A second SIGNAL is held until the first is acknowledged.
    g.write_reg(SIGNAL, 0x00AB | 0x00FF << 32);
    assert!(g.stalled());
    assert_eq!(g.siglblid & 0xFFFF, 0x1234);
    g.priv_write(P_CSR, CSR_SIGNAL);
    assert!(!g.stalled());
    assert_eq!(g.siglblid & 0xFFFF, 0x12AB);
    assert_ne!(g.csr & CSR_SIGNAL, 0);
    g.priv_write(P_CSR, CSR_SIGNAL);
    assert!(!g.irq());
    // FINISH and LABEL.
    g.write_reg(FINISH, 0);
    assert_ne!(g.priv_read(P_CSR) & CSR_FINISH, 0);
    assert!(!g.irq());
    g.priv_write(P_IMR, 0);
    assert!(g.irq());
    g.priv_write(P_CSR, CSR_FINISH);
    assert!(!g.irq());
    g.write_reg(LABEL, 0xABCD | 0xFF00 << 32);
    assert_eq!(g.priv_read(P_SIGLBLID) >> 32, 0xAB00);
    assert_eq!(g.priv_read(P_SIGLBLID + 4), 0xAB00, "upper half at +4");
    // VSYNC / HSYNC and FIELD.
    g.vsync(true);
    let csr = g.priv_read(P_CSR);
    assert_ne!(csr & CSR_VSINT, 0);
    assert_ne!(csr & CSR_FIELD, 0);
    assert!(g.irq());
    g.priv_write(P_CSR, CSR_VSINT);
    g.vsync(false);
    assert_eq!(g.priv_read(P_CSR) & CSR_FIELD, 0);
    g.priv_write(P_CSR, CSR_EVENTS);
    g.hsync();
    assert_ne!(g.priv_read(P_CSR) & CSR_HSINT, 0);
    g.priv_write(P_IMR, 1 << 10);
    assert!(!g.irq(), "HSMSK");
    // FIFO empty and the constant fields.
    assert_eq!(
        g.priv_read(P_CSR) & 0xFFFF_C000,
        CSR_FIFO_EMPTY | CSR_REV_ID
    );
}

#[test]
fn csr_reset_clears_drawing_state() {
    let mut g = new_gs();
    g.write_reg(PRIM, PRIM_TRIANGLE as u64);
    g.write_reg(XYZ2, xyz(1, 1, 0));
    write_pixel(&mut g.mem, PSMCT32, 0, 1, 9, 9, 77);
    g.priv_write(P_CSR, CSR_RESET);
    assert_eq!(g.vq_len, 0);
    assert_eq!(g.regs[FRAME_1 as usize], 0);
    assert_eq!(fb(&g, 9, 9), 77, "memory kept");
}

#[test]
fn privileged_registers_read_back_and_halves() {
    let mut g = Gs::new();
    for (i, off) in [
        P_PMODE, P_SMODE1, P_SMODE2, P_DISPFB1, P_DISPLAY2, P_BGCOLOR, P_BUSDIR,
    ]
    .into_iter()
    .enumerate()
    {
        let v = 0x1111_0000_0000 * (i as u64 + 1) + off as u64;
        g.priv_write(off, v);
        assert_eq!(g.priv_read(off), v);
    }
    g.priv_write(P_DISPLAY1 + 4, 0xDEAD);
    g.priv_write(P_DISPLAY1, 0x55);
    g.priv_write(P_DISPLAY1 + 4, 0xBEEF);
    assert_eq!(g.display1, 0xBEEF_0000_0055);
}

// ------------------------------------------------------------------ PCRTC

fn display(dx: u64, dy: u64, magh: u64, magv: u64, dw: u64, dh: u64) -> u64 {
    dx | dy << 12 | magh << 23 | magv << 27 | dw << 32 | dh << 44
}

fn dispfb(fbp: u64, fbw: u64, psm: u64, dbx: u64, dby: u64) -> u64 {
    fbp | fbw << 9 | psm << 15 | dbx << 32 | dby << 43
}

#[test]
fn pcrtc_size_magh_and_dbx() {
    let mut g = Gs::new();
    for y in 0..8 {
        for x in 0..16 {
            write_pixel(&mut g.mem, PSMCT32, 0, 1, x, y, 0x8000_0000 | x | y << 8);
        }
    }
    g.priv_write(P_PMODE, 1 | 1 << 5 | 0xFF << 8);
    g.priv_write(P_DISPFB1, dispfb(0, 1, 0, 2, 1));
    g.priv_write(P_DISPLAY1, display(100, 20, 3, 0, 8 * 4 - 1, 4 - 1));
    let mut out = Vec::new();
    assert_eq!(g.output(&mut out), (8, 4));
    // (col, row) shows buffer (2 + col, 1 + row) as 0x00RRGGBB.
    assert_eq!(out[0], (2 << 16) | (1 << 8));
    assert_eq!(out[3], (5 << 16) | (1 << 8));
    assert_eq!(out[3 * 8 + 5], (7 << 16) | (4 << 8));
    // MAGV 1: each buffer line covers two raster lines.
    g.priv_write(P_DISPLAY1, display(100, 20, 3, 1, 8 * 4 - 1, 8 - 1));
    assert_eq!(g.output(&mut out), (8, 4));
    assert_eq!(out[3 * 8], (2 << 16) | (4 << 8));
    g.priv_write(P_PMODE, 0);
    assert_eq!(g.output(&mut out), (0, 0));
}

/// Regression: interlaced FIELD reading (SMODE2 INT = 1, FFMD = 1) with a
/// frame-height DH reads (DH+1)/2 consecutive buffer lines; reading DH+1
/// lines showed the BIOS menu twice (top and bottom halves).
#[test]
fn pcrtc_field_mode_reads_half_the_frame_lines() {
    let mut g = Gs::new();
    for y in 0..8 {
        write_pixel(&mut g.mem, PSMCT32, 0, 1, 0, y, 0x8000_0000 | y << 8);
    }
    g.priv_write(P_PMODE, 1 | 1 << 5 | 0xFF << 8);
    g.priv_write(P_DISPFB1, dispfb(0, 1, 0, 0, 0));
    // 8 frame lines, MAGV 0.
    g.priv_write(P_DISPLAY1, display(0, 0, 0, 0, 0, 8 - 1));
    g.priv_write(P_SMODE2, 3);
    let mut out = Vec::new();
    assert_eq!(g.output(&mut out), (1, 4));
    let rows: Vec<u32> = out.iter().map(|p| p >> 8 & 0xFF).collect();
    assert_eq!(rows, vec![0, 1, 2, 3]);
    // FRAME reading (FFMD = 0): the whole progressive buffer.
    g.priv_write(P_SMODE2, 1);
    assert_eq!(g.output(&mut out), (1, 8));
    assert_eq!(out[7] >> 8 & 0xFF, 7);
}

#[test]
fn pcrtc_merges_circuits() {
    let mut g = Gs::new();
    write_pixel(&mut g.mem, PSMCT32, 0, 1, 0, 0, 0x8000_00C8); // R 200, A 0x80
    write_pixel(&mut g.mem, PSMCT32, 0, 1, 1, 0, 0x0000_00C8); // A 0
    write_pixel(&mut g.mem, PSMCT32, 32, 1, 0, 0, 0x0000_0064); // circuit 2: R 100
    write_pixel(&mut g.mem, PSMCT32, 32, 1, 1, 0, 0x0000_0064);
    g.priv_write(P_DISPFB1, dispfb(0, 1, 0, 0, 0));
    g.priv_write(P_DISPFB2, dispfb(1, 1, 0, 0, 0));
    g.priv_write(P_DISPLAY1, display(0, 0, 0, 0, 1, 0));
    g.priv_write(P_DISPLAY2, display(0, 0, 0, 0, 1, 0));
    g.priv_write(P_BGCOLOR, 0x10);
    let mut out = Vec::new();
    let r = |g: &Gs, out: &mut Vec<u32>| {
        g.output(out);
        out.iter().map(|p| p >> 16).collect::<Vec<_>>()
    };
    // MMOD = 1, ALP = 0x80 over circuit 2.
    g.priv_write(P_PMODE, 3 | 1 << 5 | 0x80 << 8);
    assert_eq!(r(&g, &mut out), vec![150, 150]);
    // MMOD = 0: circuit 1's own alpha (0x80 = opaque, 0 = transparent).
    g.priv_write(P_PMODE, 3);
    assert_eq!(r(&g, &mut out), vec![200, 100]);
    // SLBG = 1: BGCOLOR instead of circuit 2.
    g.priv_write(P_PMODE, 3 | 1 << 7);
    assert_eq!(r(&g, &mut out), vec![200, 0x10]);
    // Circuit 2 alone.
    g.priv_write(P_PMODE, 2);
    assert_eq!(r(&g, &mut out), vec![100, 100]);
    // Circuit 1 shifted right by DX: circuit 2 shows where 1 does not.
    g.priv_write(P_DISPLAY1, display(1, 0, 0, 0, 1, 0));
    g.priv_write(P_PMODE, 3 | 1 << 5 | 0xFF << 8);
    assert_eq!(r(&g, &mut out), vec![100, 200, 200]);
}

#[test]
fn pcrtc_display_origins_and_sampling_follow_enabled_outputs() {
    // The pair of 640x448 pictures observed in Contra has a one-line
    // phase offset. The lower edge must not add another output row.
    let mut gs = Gs::new();
    gs.priv_write(P_PMODE, 0x7f23);
    gs.priv_write(P_SMODE2, 1);
    gs.priv_write(P_DISPLAY1, display(632, 51, 3, 0, 2559, 447));
    gs.priv_write(P_DISPLAY2, display(632, 50, 3, 0, 2559, 447));
    let mut pixels = Vec::new();
    assert_eq!(gs.output(&mut pixels), (640, 448));

    // Two small windows with different clock dividers. Circuit 2
    // supplies the horizontal origin and circuit 1 the vertical one.
    gs.priv_write(P_DISPLAY1, display(108, 20, 1, 1, 15, 7));
    gs.priv_write(P_DISPLAY2, display(100, 24, 3, 0, 15, 7));
    gs.priv_write(P_SMODE2, 3);
    for (enabled, expected) in [(3, (12, 6)), (2, (4, 4)), (1, (8, 2)), (0, (0, 0))] {
        gs.priv_write(P_PMODE, enabled);
        assert_eq!(gs.output(&mut pixels), expected);
        #[cfg(feature = "host-gpu")]
        {
            use super::gpu::present::{Crtc, layout};
            let l = layout(&Crtc::from_gs(&gs));
            assert_eq!((l.w as usize, l.h as usize), expected);
            if enabled == 3 {
                assert_eq!((l.x0, l.y0, l.hu, l.vu), (100, 20, 2, 2));
            }
        }
    }
}

/// Regression: Contra blends two read circuits on one buffer, one line
/// apart, with 50 % fixed alpha. Their display union is one line taller
/// than the video raster; that extra line is covered by circuit 1 only
/// and showed its last buffer line at half brightness over BGCOLOR (a
/// dark stray row along the bottom of menus, loading screens and the
/// gameplay picture). The picture ends at the raster.
#[test]
fn pcrtc_clips_the_display_union_to_the_video_raster() {
    // Both circuits read the same buffer of `lines` rows; circuit 1 sits
    // one line below circuit 2, blended 50 % (ALP 0x7F) over BGCOLOR 0.
    let render = |smode1: u64, lines: u32, row: &dyn Fn(u32) -> u32| -> (usize, usize, Vec<u32>) {
        let mut g = Gs::new();
        for y in 0..lines {
            write_pixel(&mut g.mem, PSMCT32, 0, 10, 0, y, 0x8000_0000 | row(y));
        }
        g.priv_write(P_DISPFB1, dispfb(0, 10, 0, 0, 0));
        g.priv_write(P_DISPFB2, dispfb(0, 10, 0, 0, 0));
        g.priv_write(P_DISPLAY1, display(0, 1, 0, 0, 0, lines as u64 - 1));
        g.priv_write(P_DISPLAY2, display(0, 0, 0, 0, 0, lines as u64 - 1));
        g.priv_write(P_PMODE, 3 | 1 << 5 | 0x7F << 8);
        g.priv_write(P_BGCOLOR, 0);
        g.priv_write(P_SMODE1, smode1);
        g.priv_write(P_SMODE2, 1);
        let mut out = Vec::new();
        let (w, h) = g.output(&mut out);
        (w, h, out)
    };
    // White rows blend to white: without the clip the last row of the
    // union is circuit 1's last line over BGCOLOR, i.e. half dark.
    let white = |_| 0xFF_FFFF;
    for (smode1, lines) in [(0u64, 448u32), (3 << 13, 512)] {
        let (w, h, out) = render(smode1, lines, &white);
        assert_eq!((w, h), (1, lines as usize));
        assert!(out.iter().all(|&p| p == 0xFF_FFFF));
    }
    // A union taller than the raster is clipped to it.
    let (w, h, out) = render(0, 449, &white);
    assert_eq!((w, h), (1, 448));
    assert!(out.iter().all(|&p| p == 0xFF_FFFF));
    // The blend itself is untouched: alternating rows give
    // (255 * 127 + 127) / 255 = 127 and (255 * 128 + 127) / 255 = 128.
    let (w, h, out) = render(0, 448, &|y| if y & 1 == 0 { 0xFF_FFFF } else { 0 });
    assert_eq!((w, h), (1, 448));
    assert_eq!(out[0], 0xFF_FFFF, "circuit 2 alone");
    assert_eq!(out[1], 0x7F_7F7F);
    assert_eq!(out[2], 0x80_8080);
    assert_eq!(out[447], 0x7F_7F7F, "bottom row is the blended row");
}

#[test]
fn pcrtc_reads_16_bit_buffers() {
    let mut g = Gs::new();
    write_pixel(&mut g.mem, PSMCT16S, 0, 1, 0, 0, 0x7C1F);
    g.priv_write(P_DISPFB1, dispfb(0, 1, PSMCT16S as u64, 0, 0));
    g.priv_write(P_DISPLAY1, display(0, 0, 0, 0, 0, 0));
    g.priv_write(P_PMODE, 1 | 1 << 5 | 0xFF << 8);
    let mut out = Vec::new();
    assert_eq!(g.output(&mut out), (1, 1));
    assert_eq!(out[0], 0xF800F8);
}

// -------------------------------------------------------------------- GIF

fn tag(nloop: u32, eop: bool, pre: Option<u32>, flg: u32, nreg: u32, regs: u64) -> [u32; 4] {
    let lo = nloop as u64
        | (eop as u64) << 15
        | (pre.is_some() as u64) << 46
        | (pre.unwrap_or(0) as u64) << 47
        | (flg as u64) << 58
        | ((nreg & 15) as u64) << 60;
    [
        lo as u32,
        (lo >> 32) as u32,
        regs as u32,
        (regs >> 32) as u32,
    ]
}

fn q64(lo: u64, hi: u64) -> [u32; 4] {
    [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
}

#[test]
fn gif_packed_draws_and_reports_events() {
    let mut g = new_gs();
    let mut gif = Gif::new();
    let t = tag(
        1,
        true,
        Some(PRIM_POINT),
        FLG_PACKED,
        2,
        DESC_RGBA as u64 | (DESC_XYZ2 as u64) << 4,
    );
    assert_eq!(gif.qword(0, t, &mut g), GifEvent::InTag);
    assert!(gif.in_packet(0));
    assert_eq!(
        gif.qword(0, [0x11, 0x22, 0x33, 0x80], &mut g),
        GifEvent::InTag
    );
    assert_eq!(
        gif.qword(0, [3 * 16, 4 * 16, 0, 0], &mut g),
        GifEvent::PacketEnd
    );
    assert!(!gif.in_packet(0));
    assert_eq!(fb(&g, 3, 4), 0x8033_2211);
    assert_eq!(g.regs[PRIM as usize], PRIM_POINT as u64);
}

#[test]
fn packed_path1_batch_matches_scalar_writes_and_adc() {
    for desc in [0x412,0x512,0x413,0x513,0x41f2,0x51f2] {
        let stride = if desc>0xfff {4} else {3};
        let (mut a, mut b) = (new_gs(), new_gs());
        let (mut fast, mut slow) = (Gif::new(), Gif::new());
        let t = tag(7, true, Some(PRIM_TRIANGLE_STRIP), FLG_PACKED, stride as _, desc);
        for g in [&mut a,&mut b] {
            g.local_draw = false;
            g.events = Some(Vec::new());
        }
        // Coordinates left by an earlier packet: ST and Q outlive UV records.
        let ahead = tag(1, true, Some(PRIM_TRIANGLE_STRIP), FLG_PACKED, 3, 0x132);
        for (gif, g) in [(&mut fast, &mut a), (&mut slow, &mut b)] {
            for w in [ahead, [0x3f123456, 0x3e654321, 0x40490fdb, 0], [77, 99, 0, 0], [1, 2, 3, 4]] { gif.qword(0, w, g); }
        }
        fast.qword(0,t,&mut a);
        slow.qword(0,t,&mut b);
        let mut words = Vec::new();
        for n in 0..7 {
            words.push([n * 0x1111, 2 + (n << 13), 0x3f800000 + n, 0]);
            if stride==4 { words.push([u32::MAX;4]); }
            words.extend([[0x1234,5,6,n],
                [10*n,0x123456,0x12345678,if n == 4 { 0x8000 } else { 0x234 }]]);
        }
        assert_eq!(fast.vertices(&words[..3*stride+2],&mut a),Some((3*stride,GifEvent::InTag)));
        assert_eq!(fast.vertices(&words[3*stride..],&mut a),Some((4*stride,GifEvent::PacketEnd)));
        for w in words { slow.qword(0,w,&mut b); }
        assert_eq!(run::expand(&a.events.unwrap()),b.events.unwrap());
        assert_eq!(a.regs,b.regs);
        assert_eq!((a.vq,a.vq_len),(b.vq,b.vq_len));
        assert!(!fast.in_packet(0));
    }
}

#[test]
fn packed_batch_accepts_a_repeated_vertex_record() {
    // Three (or five) ST / RGBAQ / XYZ triples in one register list, entered
    // at every triple. Lists that only start alike stay on the scalar path.
    for (nreg, desc) in [(6u32, 0x412412u64), (9, 0x412412412), (9, 0x512512512), (15, 0x412412412412412)] {
        for skip in 0..nreg as usize {
            for short in [0, 1, 3, 4] {
                let (mut a, mut b) = (new_gs(), new_gs());
                let (mut fast, mut slow) = (Gif::new(), Gif::new());
                let t = tag(8, true, Some(PRIM_TRIANGLE_STRIP), FLG_PACKED, nreg as _, desc);
                for g in [&mut a, &mut b] {
                    g.local_draw = false;
                    g.events = Some(Vec::new());
                }
                fast.qword(0, t, &mut a);
                slow.qword(0, t, &mut b);
                let words: Vec<[u32; 4]> = (0..8 * nreg / 3).flat_map(|j| [
                    [j, 2 * j, 0x3f800000 + j, 0],
                    [0x1234, 5, 6, j],
                    [73 * j, 0x123456, 0x12345678 + j, if j % 5 == 3 { 0x8213 } else { 0x213 }],
                ]).collect();
                for &q in &words[..skip] { fast.qword(0, q, &mut a); }
                let end = words.len() - short;
                let mut at = skip;
                while at < end && let Some((n, _)) = fast.vertices(&words[at..end], &mut a) { at += n; }
                if skip % 3 != 0 {
                    assert_eq!(at, skip);
                } else {
                    // At most two records too short for a batch stay behind.
                    assert!(end - at < 9, "{skip} {at} {end}");
                }
                let mut last = None;
                for &q in &words[at..] { last = Some(fast.qword(0, q, &mut a)); }
                if let Some(last) = last { assert_eq!(last, GifEvent::PacketEnd); }
                for &q in &words { slow.qword(0, q, &mut b); }
                assert_eq!(run::expand(a.events.as_ref().unwrap()), b.events.unwrap());
                assert_eq!(a.regs, b.regs);
                assert_eq!((a.vq, a.vq_len), (b.vq, b.vq_len));
                assert!(!fast.in_packet(0));
            }
        }
    }
    for desc in [0x512412412u64, 0x412412112, 0x412e12412] {
        let mut g = new_gs();
        let mut gif = Gif::new();
        gif.qword(0, tag(8, true, Some(PRIM_TRIANGLE_STRIP), FLG_PACKED, 9, desc), &mut g);
        assert_eq!(gif.vertices(&[[0; 4]; 72], &mut g), None);
    }
}

#[test]
fn packed_strip_runs_preserve_kicks_offsets_and_queue() {
    for desc in [0x412, 0x512, 0x41f2, 0x51f2] {
        let n = if desc > 0xfff { 4 } else { 3 };
        for seed in 0..=2 {
            let (mut a, mut b) = (new_gs(), new_gs());
            let (mut fast, mut slow) = (Gif::new(), Gif::new());
            let t = tag(37, true, Some(PRIM_TRIANGLE_STRIP | CTXT as u32), FLG_PACKED, n, desc);
            for g in [&mut a, &mut b] {
                g.local_draw = false;
                g.events = Some(Vec::new());
                g.write_reg(PRMODECONT, 1);
                g.write_reg(XYOFFSET_2, 0x2345_0000_1234);
                g.write_reg(UV, 0xabc_def);
                g.write_reg(FOG, 93 << 56);
            }
            fast.qword(0, t, &mut a);
            slow.qword(0, t, &mut b);
            let mut words = Vec::new();
            for j in 0..37 {
                words.push([j, 2*j, 0x3f800000+j, 0]);
                if n == 4 { words.push([u32::MAX; 4]); }
                let adc = if j % 4 == 2 || (9..20).contains(&j) { 0x8000 } else { 0 };
                words.extend([[0x1234, 5, 6, j], [73*j, 0x123456, 0x12345678+j, adc | 0x213]]);
            }
            let split = seed * n as usize;
            for &q in &words[..split] { fast.qword(0, q, &mut a); }
            assert_eq!(fast.vertices(&words[split..], &mut a), Some((words.len()-split, GifEvent::PacketEnd)));
            for q in words { slow.qword(0, q, &mut b); }
            let expanded = run::expand(a.events.as_ref().unwrap());
            assert!(a.events.as_ref().unwrap().len() * 2 < expanded.len());
            assert_eq!(expanded, b.events.unwrap());
            assert_eq!(a.regs, b.regs);
            assert_eq!(a.vq, b.vq);
            assert_eq!(a.vq_len, b.vq_len);
        }
    }
}

#[test]
fn gif_packed_descriptor_formats() {
    let mut g = new_gs();
    let mut gif = Gif::new();
    let regs = DESC_STQ as u64
        | (DESC_RGBA as u64) << 4
        | (DESC_UV as u64) << 8
        | (DESC_FOG as u64) << 12
        | (DESC_AD as u64) << 16
        | (DESC_NOP as u64) << 20
        | (DESC_XYZF2 as u64) << 24
        | (DESC_XYZ2 as u64) << 28
        | (0x8u64) << 32; // CLAMP_1, raw 64 bits
    g.write_reg(PRIM, PRIM_POINT as u64);
    gif.qword(1, tag(1, false, None, FLG_PACKED, 9, regs), &mut g);
    let (s, t, q) = (0.5f32.to_bits(), 0.25f32.to_bits(), 2.0f32.to_bits());
    gif.qword(1, [s, t, q, 0], &mut g);
    assert_eq!(g.regs[ST as usize], s as u64 | (t as u64) << 32);
    gif.qword(1, [1, 2, 3, 4], &mut g);
    assert_eq!(
        g.regs[RGBAQ as usize],
        0x0403_0201 | (q as u64) << 32,
        "Q from the ST descriptor"
    );
    gif.qword(1, [0xF234, 0x0567, 0, 0], &mut g);
    assert_eq!(g.regs[UV as usize], 0x3234 | 0x0567 << 16);
    gif.qword(1, [0, 0, 0, 0x55 << 4], &mut g);
    assert_eq!(g.regs[FOG as usize], 0x55 << 56);
    gif.qword(1, q64(0x1234_5678_9ABC, FOGCOL as u64), &mut g);
    assert_eq!(g.regs[FOGCOL as usize], 0x1234_5678_9ABC);
    let before = g.recent.len();
    gif.qword(1, [0xFFFF_FFFF; 4], &mut g);
    assert_eq!(g.recent.len(), before, "NOP writes nothing");
    // XYZF2 with ADC = 1 goes to XYZF3 (no drawing).
    gif.qword(
        1,
        [5 * 16, 6 * 16, 0xABCDEF << 4, 0x77 << 4 | 1 << 15],
        &mut g,
    );
    assert_eq!(g.recent.back(), Some(&(XYZF3, 0x77AB_CDEF_0060_0050)));
    assert_eq!(fb(&g, 5, 6), 0);
    // XYZ2 with ADC = 0 draws.
    let ev = gif.qword(1, [7 * 16, 8 * 16, 99, 0], &mut g);
    assert_eq!(ev, GifEvent::InTag);
    assert_eq!(
        g.recent.back(),
        Some(&(XYZ2, (99 << 32) | ((8 * 16) << 16) | (7 * 16)))
    );
    assert_ne!(fb(&g, 7, 8), 0);
    assert_eq!(gif.qword(1, q64(0xC1A3, 0xFFFF), &mut g), GifEvent::TagEnd);
    assert_eq!(g.regs[CLAMP_1 as usize], 0xC1A3);
    assert!(gif.in_packet(1));
    // Q goes back to 1.0 with a new tag.
    gif.qword(
        1,
        tag(1, true, None, FLG_PACKED, 1, DESC_RGBA as u64),
        &mut g,
    );
    gif.qword(1, [0, 0, 0, 0], &mut g);
    assert_eq!(g.regs[RGBAQ as usize] >> 32, 1.0f32.to_bits() as u64);
}

#[test]
fn gif_reglist_image_and_empty_tags() {
    let mut g = new_gs();
    let mut gif = Gif::new();
    // REGLIST with an odd register count: the last upper half is padding.
    let regs = 0x8 | 0x9 << 4 | 0xA << 8;
    assert_eq!(
        gif.qword(2, tag(1, false, None, FLG_REGLIST, 3, regs), &mut g),
        GifEvent::InTag
    );
    assert_eq!(gif.qword(2, q64(0x111, 0x222), &mut g), GifEvent::InTag);
    assert_eq!(gif.qword(2, q64(0x333, 0x444), &mut g), GifEvent::TagEnd);
    assert_eq!(g.regs[CLAMP_1 as usize], 0x111);
    assert_eq!(g.regs[CLAMP_2 as usize], 0x222);
    assert_eq!(g.regs[FOG as usize], 0x333);
    // NLOOP = 0 tags end at once.
    assert_eq!(
        gif.qword(2, tag(0, false, None, FLG_PACKED, 1, 0), &mut g),
        GifEvent::TagEnd
    );
    // IMAGE: a host -> local transfer of 4 CT32 pixels in 2 quadwords.
    let mut g2 = Gs::new();
    start_upload(&mut g2, 0, 1, PSMCT32, 0, 0, 4, 1);
    assert_eq!(
        gif.qword(2, tag(2, false, None, FLG_IMAGE, 0, 0), &mut g2),
        GifEvent::InTag
    );
    gif.qword(2, q64(0x2_0000_0001, 0x4_0000_0003), &mut g2);
    assert_eq!(
        gif.qword(2, q64(0x6_0000_0005, 0x8_0000_0007), &mut g2),
        GifEvent::TagEnd
    );
    let row: Vec<u32> = (0..4).map(|x| fb(&g2, x, 0)).collect();
    assert_eq!(row, vec![1, 2, 3, 4]);
    // FLG 3 works like IMAGE.
    assert_eq!(
        gif.qword(2, tag(1, true, None, 3, 0, 0), &mut g2),
        GifEvent::InTag
    );
    assert_eq!(gif.qword(2, q64(9, 9), &mut g2), GifEvent::PacketEnd);
    // NLOOP = 0 with EOP ends the packet.
    assert_eq!(
        gif.qword(0, tag(0, true, None, FLG_PACKED, 1, 0), &mut g),
        GifEvent::PacketEnd
    );
    assert!(!gif.in_packet(0));
}

#[test]
fn gif_nreg_zero_means_16_and_pre_only_in_packed() {
    let mut g = new_gs();
    let mut gif = Gif::new();
    gif.qword(
        0,
        tag(1, true, Some(PRIM_SPRITE), FLG_PACKED, 0, u64::MAX),
        &mut g,
    );
    assert_eq!(g.regs[PRIM as usize], PRIM_SPRITE as u64);
    let mut n = 0;
    while gif.qword(0, [0; 4], &mut g) == GifEvent::InTag {
        n += 1;
    }
    assert_eq!(n + 1, 16);
    gif.qword(0, tag(1, true, Some(PRIM_LINE), FLG_IMAGE, 0, 0), &mut g);
    assert_eq!(
        g.regs[PRIM as usize], PRIM_SPRITE as u64,
        "PRE ignored for IMAGE"
    );
}

#[test]
fn gif_state_round_trips_mid_packet() {
    let mut g = new_gs();
    let mut gif = Gif::new();
    let t = tag(
        2,
        true,
        Some(PRIM_POINT),
        FLG_PACKED,
        2,
        DESC_RGBA as u64 | (DESC_XYZ2 as u64) << 4,
    );
    gif.qword(0, t, &mut g);
    gif.qword(0, [9, 0, 0, 0], &mut g);
    let mut w = aruan_snap::Writer::new();
    gif.save(&mut w);
    let mut gif2 = Gif::new();
    gif2.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    for gf in [&mut gif, &mut gif2] {
        let mut gg = new_gs();
        gg.write_reg(PRIM, PRIM_POINT as u64);
        gg.write_reg(RGBAQ, rgba(9, 0, 0, 0));
        assert_eq!(gf.qword(0, [16, 16, 0, 0], &mut gg), GifEvent::InTag);
        gf.qword(0, [4, 0, 0, 0], &mut gg);
        assert_eq!(gf.qword(0, [32, 32, 0, 0], &mut gg), GifEvent::PacketEnd);
        assert_eq!(fb(&gg, 1, 1), 9);
        assert_eq!(fb(&gg, 2, 2), 4);
    }
    assert!(
        Gif::new()
            .load(&mut aruan_snap::Reader::new(&[1, 2, 3, 4]))
            .is_err()
    );
}

// ------------------------------------------------------ state, debugging

fn scene(g: &mut Gs) {
    g.write_reg(PRIM, PRIM_TRIANGLE as u64 | IIP);
    for (i, (x, y)) in [(1, 1), (40, 7), (9, 50)].into_iter().enumerate() {
        g.write_reg(RGBAQ, rgba(80 * i as u64, 255 - 80 * i as u64, 30, 0x80));
        g.write_reg(XYZ2, xyz(x, y, 100));
    }
    g.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64);
    g.write_reg(XYZ2, xyz(3, 30, 0));
}

#[test]
fn savestate_round_trip() {
    let mut a = new_gs();
    scene(&mut a);
    a.priv_write(P_DISPLAY1, 0x1234_5678);
    start_upload(&mut a, 0x300, 1, PSMCT24, 0, 0, 3, 1);
    a.write_reg(HWREG, 0x1122_3344_5566_7788);
    let mut w = aruan_snap::Writer::new();
    a.save(&mut w);
    let mut b = Gs::new();
    b.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    assert!(a.mem == b.mem && a.regs == b.regs && a.display1 == b.display1);
    // Both continue identically: the strip and the transfer resume.
    for g in [&mut a, &mut b] {
        g.write_reg(XYZ2, xyz(20, 40, 0));
        g.write_reg(XYZ2, xyz(30, 30, 0));
        g.write_reg(HWREG, 0xAABB_CCDD_EEFF_0011);
    }
    assert!(a.mem == b.mem);
    assert!(!a.transfer_active());
    assert_eq!(read_pixel(&a.mem, PSMCT24, 0x300, 1, 2, 0), 0x11_1122);
    // Wrong magic and truncation are errors.
    assert!(b.load(&mut aruan_snap::Reader::new(&w.buf[4..])).is_err());
    assert!(
        b.load(&mut aruan_snap::Reader::new(&w.buf[..w.buf.len() - 3]))
            .is_err()
    );
}

#[test]
fn two_machines_draw_identically() {
    let mut a = new_gs();
    let mut b = new_gs();
    scene(&mut a);
    scene(&mut b);
    assert!(a.mem == b.mem);
}

#[test]
fn recent_writes_ring() {
    let mut g = Gs::new();
    for i in 0..(RECENT_LEN as u64 + 10) {
        g.write_reg(FOGCOL, i);
    }
    assert_eq!(g.recent.len(), RECENT_LEN);
    assert_eq!(g.recent.front(), Some(&(FOGCOL, 10)));
}

#[test]
fn decode_area_and_clut_colors() {
    let mut g = Gs::new();
    write_pixel(&mut g.mem, PSMCT32, 0, 1, 1, 0, 0x8011_2233);
    let v = g.decode_area(0, 1, PSMCT32, 2, 1);
    assert_eq!(v, vec![0, 0x8033_2211]);
    write_pixel(&mut g.mem, PSMCT16, 0x100, 1, 0, 0, 0x801F);
    assert_eq!(g.decode_area(0x100, 1, PSMCT16, 1, 1), vec![0x80F8_0000]);
    write_pixel(&mut g.mem, PSMT4, 0x200, 2, 0, 0, 0xF);
    assert_eq!(g.decode_area(0x200, 2, PSMT4, 1, 1), vec![0xFFFF_FFFF]);
    g.clut[3] = 0x801F;
    g.regs[TEXA as usize] = 0x80 << 32;
    let pal = g.clut_colors(PSMCT16, 0, 16);
    assert_eq!(pal[3], 0x80F8_0000);
    write_pixel(&mut g.mem, PSMT4, 0x200, 2, 1, 0, 3);
    assert_eq!(
        g.decode_area_clut(0x200, 2, PSMT4, 2, 1, Some(&pal))[1],
        0x80F8_0000
    );
}
