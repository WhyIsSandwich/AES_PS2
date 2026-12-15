// Local memory addressing, shared by the drawing and output kernels.
// `tabs` holds the in-page tables of swizzle.rs (one u32 per entry):
// PSMCT32 at 0, PSMCT16 at 2048, PSMCT16S at 6144, PSMT8 at 10240,
// PSMT4 at 18432. Addresses come back in the mode's own unit (words,
// halfwords, bytes or nibbles), wrapped at 4 MiB.

const T16: u32 = 2048u;
const T16S: u32 = 6144u;
const T8: u32 = 10240u;
const T4: u32 = 18432u;

fn ppr(bw: u32, sh: u32) -> u32 {
    return max(bw >> sh, 1u);
}

fn addr32(bp: u32, bw: u32, x0: u32, y0: u32, zx: u32) -> u32 {
    let x = x0 & 2047u;
    let y = y0 & 2047u;
    let page = (y >> 5u) * ppr(bw, 0u) + (x >> 6u);
    let inpage = tabs[((y & 31u) << 6u) + (x & 63u)] ^ (zx * 24u * 64u);
    return (bp * 64u + page * 2048u + inpage) & 0xFFFFFu;
}

fn addr16(tab: u32, zx: u32, bp: u32, bw: u32, x0: u32, y0: u32) -> u32 {
    let x = x0 & 2047u;
    let y = y0 & 2047u;
    let page = (y >> 6u) * ppr(bw, 0u) + (x >> 6u);
    let inpage = tabs[tab + ((y & 63u) << 6u) + (x & 63u)] ^ (zx * 24u * 128u);
    return (bp * 128u + page * 4096u + inpage) & 0x1FFFFFu;
}

fn addr8(bp: u32, bw: u32, x0: u32, y0: u32) -> u32 {
    let x = x0 & 2047u;
    let y = y0 & 2047u;
    let page = (y >> 6u) * ppr(bw, 1u) + (x >> 7u);
    let inpage = tabs[T8 + ((y & 63u) << 7u) + (x & 127u)];
    return (bp * 256u + page * 8192u + inpage) & 0x3FFFFFu;
}

fn addr4(bp: u32, bw: u32, x0: u32, y0: u32) -> u32 {
    let x = x0 & 2047u;
    let y = y0 & 2047u;
    let page = (y >> 7u) * ppr(bw, 1u) + (x >> 7u);
    let inpage = tabs[T4 + ((y & 127u) << 7u) + (x & 127u)];
    return (bp * 512u + page * 16384u + inpage) & 0x7FFFFFu;
}

// Word index, shift and mask of a pixel in any mode.
struct Loc {
    w: u32,
    sh: u32,
    mask: u32,
}

fn locate(psm: u32, bp: u32, bw: u32, x: u32, y: u32) -> Loc {
    switch psm {
        case 0x01u: {
            return Loc(addr32(bp, bw, x, y, 0u), 0u, 0xFFFFFFu);
        }
        case 0x02u: {
            let h = addr16(T16, 0u, bp, bw, x, y);
            return Loc(h >> 1u, (h & 1u) * 16u, 0xFFFFu);
        }
        case 0x0Au: {
            let h = addr16(T16S, 0u, bp, bw, x, y);
            return Loc(h >> 1u, (h & 1u) * 16u, 0xFFFFu);
        }
        case 0x13u: {
            let b = addr8(bp, bw, x, y);
            return Loc(b >> 2u, (b & 3u) * 8u, 0xFFu);
        }
        case 0x14u: {
            let n = addr4(bp, bw, x, y);
            return Loc(n >> 3u, (n & 7u) * 4u, 0xFu);
        }
        case 0x1Bu: {
            return Loc(addr32(bp, bw, x, y, 0u), 24u, 0xFFu);
        }
        case 0x24u: {
            return Loc(addr32(bp, bw, x, y, 0u), 24u, 0xFu);
        }
        case 0x2Cu: {
            return Loc(addr32(bp, bw, x, y, 0u), 28u, 0xFu);
        }
        case 0x30u: {
            return Loc(addr32(bp, bw, x, y, 1u), 0u, 0xFFFFFFFFu);
        }
        case 0x31u: {
            return Loc(addr32(bp, bw, x, y, 1u), 0u, 0xFFFFFFu);
        }
        case 0x32u: {
            let h = addr16(T16, 1u, bp, bw, x, y);
            return Loc(h >> 1u, (h & 1u) * 16u, 0xFFFFu);
        }
        case 0x3Au: {
            let h = addr16(T16S, 1u, bp, bw, x, y);
            return Loc(h >> 1u, (h & 1u) * 16u, 0xFFFFu);
        }
        default: {
            return Loc(addr32(bp, bw, x, y, 0u), 0u, 0xFFFFFFFFu);
        }
    }
}

fn psm_bits(psm: u32) -> u32 {
    switch psm {
        case 0x01u, 0x31u: {
            return 24u;
        }
        case 0x02u, 0x0Au, 0x32u, 0x3Au: {
            return 16u;
        }
        case 0x13u, 0x1Bu: {
            return 8u;
        }
        case 0x14u, 0x24u, 0x2Cu: {
            return 4u;
        }
        default: {
            return 32u;
        }
    }
}

// Frame buffer pixel as a 32-bit colour (fb_color in pixel.rs).
fn fb_color(raw: u32, psm: u32) -> u32 {
    if fb_is16(psm) {
        let a = select(0u, 0x80u, (raw & 0x8000u) != 0u);
        return ((raw & 0x1Fu) << 3u) | (((raw >> 5u) & 0x1Fu) << 11u) | (((raw >> 10u) & 0x1Fu) << 19u)
            | (a << 24u);
    }
    if fb_is24(psm) {
        return (raw & 0xFFFFFFu) | (0x80u << 24u);
    }
    return raw;
}

fn fb_is16(psm: u32) -> bool {
    return psm == 0x02u || psm == 0x0Au || psm == 0x32u || psm == 0x3Au;
}

fn fb_is24(psm: u32) -> bool {
    return psm == 0x01u || psm == 0x31u;
}
