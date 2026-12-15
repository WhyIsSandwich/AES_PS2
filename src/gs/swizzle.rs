//! Local memory layouts (GS User's Manual, "Pixel storage format").
//!
//! Memory is 4 MiB = 512 pages of 8 KiB; a page is 32 blocks of 256
//! bytes; a block is 4 columns of 64 bytes. Each storage mode arranges
//! pixels in a page differently. The arrangement inside one page is a
//! table built at compile time; the page index comes from the buffer
//! width. Addresses are returned in the mode's own unit: 32-bit words
//! (CT32/24, Z32/24 and the T8H/T4HL/T4HH modes, which live in the top
//! bits of a CT32 word), 16-bit halfwords (CT16/16S, Z16/16S), bytes (T8)
//! or nibbles (T4).

use super::regs::*;

pub const MEM_SIZE: usize = 4 << 20;
const WORDS: usize = MEM_SIZE / 4;

/// Block arrangement of a PSMCT32 page (8 x 4 blocks of 8x8 pixels);
/// also PSMT8 (blocks of 16x16).
pub const BLOCK32: [[u8; 8]; 4] = [
    [0, 1, 4, 5, 16, 17, 20, 21],
    [2, 3, 6, 7, 18, 19, 22, 23],
    [8, 9, 12, 13, 24, 25, 28, 29],
    [10, 11, 14, 15, 26, 27, 30, 31],
];

/// Block arrangement of a PSMCT16 page (4 x 8 blocks of 16x8 pixels);
/// also PSMT4 (blocks of 32x16).
pub const BLOCK16: [[u8; 4]; 8] = [
    [0, 2, 8, 10],
    [1, 3, 9, 11],
    [4, 6, 12, 14],
    [5, 7, 13, 15],
    [16, 18, 24, 26],
    [17, 19, 25, 27],
    [20, 22, 28, 30],
    [21, 23, 29, 31],
];

/// Block arrangement of a PSMCT16S page.
pub const BLOCK16S: [[u8; 4]; 8] = [
    [0, 2, 16, 18],
    [1, 3, 17, 19],
    [8, 10, 24, 26],
    [9, 11, 25, 27],
    [4, 6, 20, 22],
    [5, 7, 21, 23],
    [12, 14, 28, 30],
    [13, 15, 29, 31],
];

/// Word order inside a 64-byte column (8x2 words).
pub const COLUMN32: [[u8; 8]; 2] = [[0, 1, 4, 5, 8, 9, 12, 13], [2, 3, 6, 7, 10, 11, 14, 15]];

/// The Z modes use the colour arrangement with the block number XOR 24.
pub const Z_BLOCK_XOR: u32 = 24;

const fn build32() -> [u16; 64 * 32] {
    let mut t = [0u16; 64 * 32];
    let mut y = 0;
    while y < 32 {
        let mut x = 0;
        while x < 64 {
            let block = BLOCK32[y / 8][x / 8] as usize;
            let by = y % 8;
            let w = COLUMN32[by % 2][x % 8] as usize;
            t[y * 64 + x] = (block * 64 + (by / 2) * 16 + w) as u16;
            x += 1;
        }
        y += 1;
    }
    t
}

const fn build16(tab: &[[u8; 4]; 8]) -> [u16; 64 * 64] {
    let mut t = [0u16; 64 * 64];
    let mut y = 0;
    while y < 64 {
        let mut x = 0;
        while x < 64 {
            let block = tab[y / 8][x / 16] as usize;
            let bx = x % 16;
            let by = y % 8;
            let w = COLUMN32[by % 2][bx % 8] as usize;
            t[y * 64 + x] = (block * 128 + (by / 2) * 32 + w * 2 + bx / 8) as u16;
            x += 1;
        }
        y += 1;
    }
    t
}

/// 8- and 4-bit columns hold 16x4 / 32x4 pixels in the 8x2 words of a
/// column: row pairs share a word, the second pair is rotated by half a
/// column, and odd columns swap which pair is rotated.
const fn column_small(bx: usize, by: usize) -> (usize, usize) {
    let col = by / 4;
    let cy = by % 4;
    let rot = ((cy >> 1) ^ (col & 1)) & 1;
    let cx = ((bx & 7) + 4 * rot) & 7;
    let w = COLUMN32[cy & 1][cx] as usize;
    let sub = (cy >> 1) + (bx >> 3) * 2;
    (col * 16 + w, sub)
}

const fn build8() -> [u16; 128 * 64] {
    let mut t = [0u16; 128 * 64];
    let mut y = 0;
    while y < 64 {
        let mut x = 0;
        while x < 128 {
            let block = BLOCK32[y / 16][x / 16] as usize;
            let (w, sub) = column_small(x % 16, y % 16);
            t[y * 128 + x] = (block * 256 + w * 4 + sub) as u16;
            x += 1;
        }
        y += 1;
    }
    t
}

const fn build4() -> [u16; 128 * 128] {
    let mut t = [0u16; 128 * 128];
    let mut y = 0;
    while y < 128 {
        let mut x = 0;
        while x < 128 {
            let block = BLOCK16[y / 16][x / 32] as usize;
            let (w, sub) = column_small(x % 32, y % 16);
            t[y * 128 + x] = (block * 512 + w * 8 + sub) as u16;
            x += 1;
        }
        y += 1;
    }
    t
}

/// In-page word offsets of PSMCT32 (64x32).
pub static PAGE32: [u16; 64 * 32] = build32();
/// In-page halfword offsets of PSMCT16 (64x64).
pub static PAGE16: [u16; 64 * 64] = build16(&BLOCK16);
/// In-page halfword offsets of PSMCT16S (64x64).
pub static PAGE16S: [u16; 64 * 64] = build16(&BLOCK16S);
/// In-page byte offsets of PSMT8 (128x64).
pub static PAGE8: [u16; 128 * 64] = build8();
/// In-page nibble offsets of PSMT4 (128x128).
pub static PAGE4: [u16; 128 * 128] = build4();

/// assumption: pages per buffer row = BW * 64 / page width, at least 1
/// (BW 0, or an odd BW for the 128-wide 8/4-bit pages, is not defined).
#[inline]
fn pages_per_row(bw: u32, shift: u32) -> u32 {
    (bw >> shift).max(1)
}

/// assumption: the block base BP is added to the in-page block number
/// (carrying into the page), and the address wraps at 4 MiB.
#[inline]
fn compose(
    bp: u32,
    page: u32,
    inpage: u32,
    block_units: u32,
    page_units: u32,
    total: usize,
) -> usize {
    ((bp as usize) * block_units as usize + page as usize * page_units as usize + inpage as usize)
        & (total - 1)
}

/// Word address of a PSMCT32 / PSMCT24 pixel.
pub fn addr_psmct32(bp: u32, bw: u32, x: u32, y: u32) -> usize {
    let (x, y) = (x & 2047, y & 2047);
    let page = (y / 32) * pages_per_row(bw, 0) + x / 64;
    compose(
        bp,
        page,
        PAGE32[(y % 32 * 64 + x % 64) as usize] as u32,
        64,
        2048,
        WORDS,
    )
}

/// Word address of a PSMZ32 / PSMZ24 pixel.
pub fn addr_psmz32(bp: u32, bw: u32, x: u32, y: u32) -> usize {
    let (x, y) = (x & 2047, y & 2047);
    let page = (y / 32) * pages_per_row(bw, 0) + x / 64;
    let inpage = PAGE32[(y % 32 * 64 + x % 64) as usize] as u32 ^ (Z_BLOCK_XOR * 64);
    compose(bp, page, inpage, 64, 2048, WORDS)
}

fn addr16(table: &[u16; 4096], xor: u32, bp: u32, bw: u32, x: u32, y: u32) -> usize {
    let (x, y) = (x & 2047, y & 2047);
    let page = (y / 64) * pages_per_row(bw, 0) + x / 64;
    let inpage = table[(y % 64 * 64 + x % 64) as usize] as u32 ^ (xor * 128);
    compose(bp, page, inpage, 128, 4096, WORDS * 2)
}

/// Halfword address of a PSMCT16 pixel.
pub fn addr_psmct16(bp: u32, bw: u32, x: u32, y: u32) -> usize {
    addr16(&PAGE16, 0, bp, bw, x, y)
}

/// Halfword address of a PSMCT16S pixel.
pub fn addr_psmct16s(bp: u32, bw: u32, x: u32, y: u32) -> usize {
    addr16(&PAGE16S, 0, bp, bw, x, y)
}

/// Halfword address of a PSMZ16 pixel.
pub fn addr_psmz16(bp: u32, bw: u32, x: u32, y: u32) -> usize {
    addr16(&PAGE16, Z_BLOCK_XOR, bp, bw, x, y)
}

/// Halfword address of a PSMZ16S pixel.
pub fn addr_psmz16s(bp: u32, bw: u32, x: u32, y: u32) -> usize {
    addr16(&PAGE16S, Z_BLOCK_XOR, bp, bw, x, y)
}

/// Byte address of a PSMT8 pixel.
pub fn addr_psmt8(bp: u32, bw: u32, x: u32, y: u32) -> usize {
    let (x, y) = (x & 2047, y & 2047);
    let page = (y / 64) * pages_per_row(bw, 1) + x / 128;
    compose(
        bp,
        page,
        PAGE8[(y % 64 * 128 + x % 128) as usize] as u32,
        256,
        8192,
        MEM_SIZE,
    )
}

/// Nibble address of a PSMT4 pixel.
pub fn addr_psmt4(bp: u32, bw: u32, x: u32, y: u32) -> usize {
    let (x, y) = (x & 2047, y & 2047);
    let page = (y / 128) * pages_per_row(bw, 1) + x / 128;
    compose(
        bp,
        page,
        PAGE4[(y % 128 * 128 + x % 128) as usize] as u32,
        512,
        16384,
        MEM_SIZE * 2,
    )
}

#[inline]
pub fn rd32(mem: &[u8], word: usize) -> u32 {
    let a = word * 4;
    u32::from_le_bytes([mem[a], mem[a + 1], mem[a + 2], mem[a + 3]])
}

#[inline]
pub fn wr32(mem: &mut [u8], word: usize, v: u32) {
    mem[word * 4..word * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn rd16(mem: &[u8], hw: usize) -> u32 {
    u16::from_le_bytes([mem[hw * 2], mem[hw * 2 + 1]]) as u32
}

#[inline]
pub fn wr16(mem: &mut [u8], hw: usize, v: u32) {
    mem[hw * 2..hw * 2 + 2].copy_from_slice(&(v as u16).to_le_bytes());
}

#[inline]
pub fn rd4(mem: &[u8], nib: usize) -> u32 {
    (mem[nib >> 1] as u32 >> ((nib & 1) * 4)) & 15
}

#[inline]
pub fn wr4(mem: &mut [u8], nib: usize, v: u32) {
    let s = (nib & 1) * 4;
    let b = &mut mem[nib >> 1];
    *b = (*b & !(15 << s)) | (((v & 15) as u8) << s);
}

/// Reads the raw value of a pixel: the stored bits of its mode, right
/// aligned (CT24/Z24: low 24 bits, T8H: bits 31:24 of the word, ...).
/// Unknown modes read as PSMCT32.
pub fn read_pixel(mem: &[u8], psm: u32, bp: u32, bw: u32, x: u32, y: u32) -> u32 {
    match psm {
        PSMCT24 => rd32(mem, addr_psmct32(bp, bw, x, y)) & 0xFF_FFFF,
        PSMCT16 => rd16(mem, addr_psmct16(bp, bw, x, y)),
        PSMCT16S => rd16(mem, addr_psmct16s(bp, bw, x, y)),
        PSMT8 => mem[addr_psmt8(bp, bw, x, y)] as u32,
        PSMT4 => rd4(mem, addr_psmt4(bp, bw, x, y)),
        PSMT8H => rd32(mem, addr_psmct32(bp, bw, x, y)) >> 24,
        PSMT4HL => (rd32(mem, addr_psmct32(bp, bw, x, y)) >> 24) & 15,
        PSMT4HH => rd32(mem, addr_psmct32(bp, bw, x, y)) >> 28,
        PSMZ32 => rd32(mem, addr_psmz32(bp, bw, x, y)),
        PSMZ24 => rd32(mem, addr_psmz32(bp, bw, x, y)) & 0xFF_FFFF,
        PSMZ16 => rd16(mem, addr_psmz16(bp, bw, x, y)),
        PSMZ16S => rd16(mem, addr_psmz16s(bp, bw, x, y)),
        _ => rd32(mem, addr_psmct32(bp, bw, x, y)),
    }
}

/// Writes the raw value of a pixel; modes narrower than their storage
/// unit keep the other bits (CT24/Z24 keep bits 31:24, T8H keeps 23:0).
pub fn write_pixel(mem: &mut [u8], psm: u32, bp: u32, bw: u32, x: u32, y: u32, v: u32) {
    let merge = |mem: &mut [u8], a: usize, mask: u32, v: u32| {
        let old = rd32(mem, a);
        wr32(mem, a, (old & !mask) | (v & mask));
    };
    match psm {
        PSMCT24 => merge(mem, addr_psmct32(bp, bw, x, y), 0xFF_FFFF, v),
        PSMCT16 => wr16(mem, addr_psmct16(bp, bw, x, y), v),
        PSMCT16S => wr16(mem, addr_psmct16s(bp, bw, x, y), v),
        PSMT8 => mem[addr_psmt8(bp, bw, x, y)] = v as u8,
        PSMT4 => wr4(mem, addr_psmt4(bp, bw, x, y), v),
        PSMT8H => merge(mem, addr_psmct32(bp, bw, x, y), 0xFF00_0000, v << 24),
        PSMT4HL => merge(mem, addr_psmct32(bp, bw, x, y), 0x0F00_0000, v << 24),
        PSMT4HH => merge(mem, addr_psmct32(bp, bw, x, y), 0xF000_0000, v << 28),
        PSMZ32 => wr32(mem, addr_psmz32(bp, bw, x, y), v),
        PSMZ24 => merge(mem, addr_psmz32(bp, bw, x, y), 0xFF_FFFF, v),
        PSMZ16 => wr16(mem, addr_psmz16(bp, bw, x, y), v),
        PSMZ16S => wr16(mem, addr_psmz16s(bp, bw, x, y), v),
        _ => wr32(mem, addr_psmct32(bp, bw, x, y), v),
    }
}
