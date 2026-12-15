//! GS register addresses, pixel storage modes and plain-data field
//! decoders (GS User's Manual, register descriptions).

// General purpose registers (A+D / REGLIST addresses).
pub const PRIM: u8 = 0x00;
pub const RGBAQ: u8 = 0x01;
pub const ST: u8 = 0x02;
pub const UV: u8 = 0x03;
pub const XYZF2: u8 = 0x04;
pub const XYZ2: u8 = 0x05;
pub const TEX0_1: u8 = 0x06;
pub const TEX0_2: u8 = 0x07;
pub const CLAMP_1: u8 = 0x08;
pub const CLAMP_2: u8 = 0x09;
pub const FOG: u8 = 0x0A;
pub const XYZF3: u8 = 0x0C;
pub const XYZ3: u8 = 0x0D;
pub const TEX1_1: u8 = 0x14;
pub const TEX1_2: u8 = 0x15;
pub const TEX2_1: u8 = 0x16;
pub const TEX2_2: u8 = 0x17;
pub const XYOFFSET_1: u8 = 0x18;
pub const XYOFFSET_2: u8 = 0x19;
pub const PRMODECONT: u8 = 0x1A;
pub const PRMODE: u8 = 0x1B;
pub const TEXCLUT: u8 = 0x1C;
pub const SCANMSK: u8 = 0x22;
pub const MIPTBP1_1: u8 = 0x34;
pub const MIPTBP1_2: u8 = 0x35;
pub const MIPTBP2_1: u8 = 0x36;
pub const MIPTBP2_2: u8 = 0x37;
pub const TEXA: u8 = 0x3B;
pub const FOGCOL: u8 = 0x3D;
pub const TEXFLUSH: u8 = 0x3F;
pub const SCISSOR_1: u8 = 0x40;
pub const SCISSOR_2: u8 = 0x41;
pub const ALPHA_1: u8 = 0x42;
pub const ALPHA_2: u8 = 0x43;
pub const DIMX: u8 = 0x44;
pub const DTHE: u8 = 0x45;
pub const COLCLAMP: u8 = 0x46;
pub const TEST_1: u8 = 0x47;
pub const TEST_2: u8 = 0x48;
pub const PABE: u8 = 0x49;
pub const FBA_1: u8 = 0x4A;
pub const FBA_2: u8 = 0x4B;
pub const FRAME_1: u8 = 0x4C;
pub const FRAME_2: u8 = 0x4D;
pub const ZBUF_1: u8 = 0x4E;
pub const ZBUF_2: u8 = 0x4F;
pub const BITBLTBUF: u8 = 0x50;
pub const TRXPOS: u8 = 0x51;
pub const TRXREG: u8 = 0x52;
pub const TRXDIR: u8 = 0x53;
pub const HWREG: u8 = 0x54;
pub const SIGNAL: u8 = 0x60;
pub const FINISH: u8 = 0x61;
pub const LABEL: u8 = 0x62;

/// Number of general register slots kept (addresses 0x00..=0x7F).
pub const NREGS: usize = 0x80;

// Privileged register offsets from 0x1200_0000.
pub const P_PMODE: u32 = 0x0000;
pub const P_SMODE1: u32 = 0x0010;
pub const P_SMODE2: u32 = 0x0020;
pub const P_SRFSH: u32 = 0x0030;
pub const P_SYNCH1: u32 = 0x0040;
pub const P_SYNCH2: u32 = 0x0050;
pub const P_SYNCV: u32 = 0x0060;
pub const P_DISPFB1: u32 = 0x0070;
pub const P_DISPLAY1: u32 = 0x0080;
pub const P_DISPFB2: u32 = 0x0090;
pub const P_DISPLAY2: u32 = 0x00A0;
pub const P_EXTBUF: u32 = 0x00B0;
pub const P_EXTDATA: u32 = 0x00C0;
pub const P_EXTWRITE: u32 = 0x00D0;
pub const P_BGCOLOR: u32 = 0x00E0;
pub const P_CSR: u32 = 0x1000;
pub const P_IMR: u32 = 0x1010;
pub const P_BUSDIR: u32 = 0x1040;
pub const P_SIGLBLID: u32 = 0x1080;

// Pixel storage modes.
pub const PSMCT32: u32 = 0x00;
pub const PSMCT24: u32 = 0x01;
pub const PSMCT16: u32 = 0x02;
pub const PSMCT16S: u32 = 0x0A;
pub const PSMT8: u32 = 0x13;
pub const PSMT4: u32 = 0x14;
pub const PSMT8H: u32 = 0x1B;
pub const PSMT4HL: u32 = 0x24;
pub const PSMT4HH: u32 = 0x2C;
pub const PSMZ32: u32 = 0x30;
pub const PSMZ24: u32 = 0x31;
pub const PSMZ16: u32 = 0x32;
pub const PSMZ16S: u32 = 0x3A;

// Primitive types (PRIM bits 2:0).
pub const PRIM_POINT: u32 = 0;
pub const PRIM_LINE: u32 = 1;
pub const PRIM_LINE_STRIP: u32 = 2;
pub const PRIM_TRIANGLE: u32 = 3;
pub const PRIM_TRIANGLE_STRIP: u32 = 4;
pub const PRIM_TRIANGLE_FAN: u32 = 5;
pub const PRIM_SPRITE: u32 = 6;

#[inline]
pub fn bits(v: u64, lo: u32, n: u32) -> u32 {
    ((v >> lo) & ((1u64 << n) - 1)) as u32
}

#[inline]
fn bit(v: u64, b: u32) -> bool {
    (v >> b) & 1 != 0
}

/// Sign-extends the low `n` bits of `v`.
#[inline]
pub fn sext(v: u32, n: u32) -> i32 {
    ((v << (32 - n)) as i32) >> (32 - n)
}

/// Drawing attributes (PRIM bits 3..10, PRMODE).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrimAttr {
    pub iip: bool,
    pub tme: bool,
    pub fge: bool,
    pub abe: bool,
    pub aa1: bool,
    pub fst: bool,
    pub ctxt: bool,
    pub fix: bool,
}

impl PrimAttr {
    pub fn from(v: u64) -> Self {
        Self {
            iip: bit(v, 3),
            tme: bit(v, 4),
            fge: bit(v, 5),
            abe: bit(v, 6),
            aa1: bit(v, 7),
            fst: bit(v, 8),
            ctxt: bit(v, 9),
            fix: bit(v, 10),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tex0 {
    pub tbp0: u32,
    pub tbw: u32,
    pub psm: u32,
    pub tw: u32,
    pub th: u32,
    pub tcc: bool,
    pub tfx: u32,
    pub cbp: u32,
    pub cpsm: u32,
    pub csm: bool,
    pub csa: u32,
    pub cld: u32,
}

impl Tex0 {
    pub fn from(v: u64) -> Self {
        Self {
            tbp0: bits(v, 0, 14),
            tbw: bits(v, 14, 6),
            psm: bits(v, 20, 6),
            tw: bits(v, 26, 4),
            th: bits(v, 30, 4),
            tcc: bit(v, 34),
            tfx: bits(v, 35, 2),
            cbp: bits(v, 37, 14),
            cpsm: bits(v, 51, 4),
            csm: bit(v, 55),
            csa: bits(v, 56, 5),
            cld: bits(v, 61, 3),
        }
    }
}

/// TEX2 carries PSM and the CLUT fields of TEX0.
pub const TEX2_MASK: u64 = (0x3F << 20) | (!0u64 << 37);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Clamp {
    pub wms: u32,
    pub wmt: u32,
    pub minu: u32,
    pub maxu: u32,
    pub minv: u32,
    pub maxv: u32,
}

impl Clamp {
    pub fn from(v: u64) -> Self {
        Self {
            wms: bits(v, 0, 2),
            wmt: bits(v, 2, 2),
            minu: bits(v, 4, 10),
            maxu: bits(v, 14, 10),
            minv: bits(v, 24, 10),
            maxv: bits(v, 34, 10),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tex1 {
    pub lcm: bool,
    pub mxl: u32,
    pub mmag: bool,
    pub mmin: u32,
    pub mtba: bool,
    pub l: u32,
    /// LOD bias in 1/16 units (signed 7.4 fixed point).
    pub k: i32,
}

impl Tex1 {
    pub fn from(v: u64) -> Self {
        Self {
            lcm: bit(v, 0),
            mxl: bits(v, 2, 3),
            mmag: bit(v, 5),
            mmin: bits(v, 6, 3),
            mtba: bit(v, 9),
            l: bits(v, 19, 2),
            k: sext(bits(v, 32, 12), 12),
        }
    }
}

/// MIPTBP1 (levels 1-3) or MIPTBP2 (levels 4-6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Miptbp {
    pub tbp: [u32; 3],
    pub tbw: [u32; 3],
}

impl Miptbp {
    pub fn from(v: u64) -> Self {
        Self {
            tbp: [bits(v, 0, 14), bits(v, 20, 14), bits(v, 40, 14)],
            tbw: [bits(v, 14, 6), bits(v, 34, 6), bits(v, 54, 6)],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XyOffset {
    pub ofx: u32,
    pub ofy: u32,
}

impl XyOffset {
    pub fn from(v: u64) -> Self {
        Self {
            ofx: bits(v, 0, 16),
            ofy: bits(v, 32, 16),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scissor {
    pub x0: u32,
    pub x1: u32,
    pub y0: u32,
    pub y1: u32,
}

impl Scissor {
    pub fn from(v: u64) -> Self {
        Self {
            x0: bits(v, 0, 11),
            x1: bits(v, 16, 11),
            y0: bits(v, 32, 11),
            y1: bits(v, 48, 11),
        }
    }
}

/// ALPHA: Cv = (A - B) * C >> 7 + D.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Alpha {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub d: u32,
    pub fix: u32,
}

impl Alpha {
    pub fn from(v: u64) -> Self {
        Self {
            a: bits(v, 0, 2),
            b: bits(v, 2, 2),
            c: bits(v, 4, 2),
            d: bits(v, 6, 2),
            fix: bits(v, 32, 8),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Test {
    pub ate: bool,
    pub atst: u32,
    pub aref: u32,
    pub afail: u32,
    pub date: bool,
    pub datm: bool,
    pub zte: bool,
    pub ztst: u32,
}

impl Test {
    pub fn from(v: u64) -> Self {
        Self {
            ate: bit(v, 0),
            atst: bits(v, 1, 3),
            aref: bits(v, 4, 8),
            afail: bits(v, 12, 2),
            date: bit(v, 14),
            datm: bit(v, 15),
            zte: bit(v, 16),
            ztst: bits(v, 17, 2),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    /// Base in pages (2048 words).
    pub fbp: u32,
    pub fbw: u32,
    pub psm: u32,
    pub fbmsk: u32,
}

impl Frame {
    pub fn from(v: u64) -> Self {
        Self {
            fbp: bits(v, 0, 9),
            fbw: bits(v, 16, 6),
            psm: bits(v, 24, 6),
            fbmsk: bits(v, 32, 32),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Zbuf {
    /// Base in pages (2048 words).
    pub zbp: u32,
    /// Full Z storage mode code (0x30 | field).
    pub psm: u32,
    pub zmsk: bool,
}

impl Zbuf {
    pub fn from(v: u64) -> Self {
        Self {
            zbp: bits(v, 0, 9),
            psm: 0x30 | bits(v, 24, 4),
            zmsk: bit(v, 32),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Texa {
    pub ta0: u32,
    pub aem: bool,
    pub ta1: u32,
}

impl Texa {
    pub fn from(v: u64) -> Self {
        Self {
            ta0: bits(v, 0, 8),
            aem: bit(v, 15),
            ta1: bits(v, 32, 8),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Texclut {
    pub cbw: u32,
    pub cou: u32,
    pub cov: u32,
}

impl Texclut {
    pub fn from(v: u64) -> Self {
        Self {
            cbw: bits(v, 0, 6),
            cou: bits(v, 6, 6),
            cov: bits(v, 12, 10),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bitbltbuf {
    pub sbp: u32,
    pub sbw: u32,
    pub spsm: u32,
    pub dbp: u32,
    pub dbw: u32,
    pub dpsm: u32,
}

impl Bitbltbuf {
    pub fn from(v: u64) -> Self {
        Self {
            sbp: bits(v, 0, 14),
            sbw: bits(v, 16, 6),
            spsm: bits(v, 24, 6),
            dbp: bits(v, 32, 14),
            dbw: bits(v, 48, 6),
            dpsm: bits(v, 56, 6),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Trxpos {
    pub ssax: u32,
    pub ssay: u32,
    pub dsax: u32,
    pub dsay: u32,
    pub dir: u32,
}

impl Trxpos {
    pub fn from(v: u64) -> Self {
        Self {
            ssax: bits(v, 0, 11),
            ssay: bits(v, 16, 11),
            dsax: bits(v, 32, 11),
            dsay: bits(v, 48, 11),
            dir: bits(v, 59, 2),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Trxreg {
    pub rrw: u32,
    pub rrh: u32,
}

impl Trxreg {
    pub fn from(v: u64) -> Self {
        Self {
            rrw: bits(v, 0, 12),
            rrh: bits(v, 32, 12),
        }
    }
}

/// DIMX: 4x4 signed 3-bit dither values, `[y & 3][x & 3]`.
pub fn dimx(v: u64) -> [[i32; 4]; 4] {
    let mut m = [[0; 4]; 4];
    for (y, row) in m.iter_mut().enumerate() {
        for (x, e) in row.iter_mut().enumerate() {
            *e = sext(bits(v, (y * 16 + x * 4) as u32, 3), 3);
        }
    }
    m
}

/// DISPFB1/2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dispfb {
    /// Base in pages (2048 words).
    pub fbp: u32,
    pub fbw: u32,
    pub psm: u32,
    pub dbx: u32,
    pub dby: u32,
}

impl Dispfb {
    pub fn from(v: u64) -> Self {
        Self {
            fbp: bits(v, 0, 9),
            fbw: bits(v, 9, 6),
            psm: bits(v, 15, 5),
            dbx: bits(v, 32, 11),
            dby: bits(v, 43, 11),
        }
    }
}

/// DISPLAY1/2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Display {
    pub dx: u32,
    pub dy: u32,
    pub magh: u32,
    pub magv: u32,
    pub dw: u32,
    pub dh: u32,
}

impl Display {
    pub fn from(v: u64) -> Self {
        Self {
            dx: bits(v, 0, 12),
            dy: bits(v, 12, 11),
            magh: bits(v, 23, 4),
            magv: bits(v, 27, 2),
            dw: bits(v, 32, 12),
            dh: bits(v, 44, 11),
        }
    }
}

/// PMODE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pmode {
    pub en1: bool,
    pub en2: bool,
    pub mmod: bool,
    pub amod: bool,
    pub slbg: bool,
    pub alp: u32,
}

impl Pmode {
    pub fn from(v: u64) -> Self {
        Self {
            en1: bit(v, 0),
            en2: bit(v, 1),
            mmod: bit(v, 5),
            amod: bit(v, 6),
            slbg: bit(v, 7),
            alp: bits(v, 8, 8),
        }
    }
}

/// Bits per pixel of a storage mode (transfer packing). Unknown codes
/// count as 32 bits.
pub fn psm_bits(psm: u32) -> u32 {
    match psm {
        PSMCT24 | PSMZ24 => 24,
        PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => 16,
        PSMT8 | PSMT8H => 8,
        PSMT4 | PSMT4HL | PSMT4HH => 4,
        _ => 32,
    }
}

/// True for the indexed (CLUT) texture formats.
pub fn psm_indexed(psm: u32) -> bool {
    matches!(psm, PSMT8 | PSMT8H | PSMT4 | PSMT4HL | PSMT4HH)
}
