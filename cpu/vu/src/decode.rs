//! Instruction decoding into a compact op form (decode once, execute many:
//! the same form can feed a recompiler later).
//!
//! VU User's Manual, "Instruction Formats" / "Micro Instruction
//! Reference". A micro instruction is 64 bits: the upper word (bits 63-32)
//! holds the I E M D T bits (31-27 of the word) and an FMAC operation,
//! the lower word an FDIV / EFU / integer / load-store / branch operation.
//!
//! Upper word: dest 24-21 (x y z w), ft 20-16, fs 15-11, fd 10-6,
//! opcode 5-0; opcodes 0x3C-0x3F select the second table with
//! code = (bits 10-6) << 2 | bits 1-0.
//! Lower word: opcode 31-25; 0x40 selects the register form with
//! opcode 5-0, where 0x3C-0x3F select the extended table with
//! code = (bits 10-6) << 2 | bits 1-0. Fields: dest 24-21, ft/it 20-16,
//! fs/is 15-11, id / imm5 10-6, fsf 22-21, ftf 24-23, imm11 10-0,
//! imm15 = bits 24-21 : 10-0, imm12 = bit 21 : 10-0, imm24 = 23-0.

pub use crate::efu::Efu;

/// Second operand of an FMAC operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    /// ft, field by field.
    Ft,
    /// ft's one field (0 = x .. 3 = w) broadcast.
    Bc(u8),
    Q,
    I,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmac {
    Add,
    Sub,
    Madd,
    Msub,
    Mul,
    Max,
    Mini,
}

impl Fmac {
    /// Whether the operation sets the MAC / status flags (MAX and MINI
    /// don't).
    pub const fn flags(self) -> bool {
        !matches!(self, Fmac::Max | Fmac::Mini)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Upper {
    Nop,
    /// `fd.dest = fs op src` (or ACC when `acc`).
    Arith {
        op: Fmac,
        src: Src,
        acc: bool,
        dest: u8,
        fd: u8,
        fs: u8,
        ft: u8,
    },
    Opmula {
        fs: u8,
        ft: u8,
    },
    Opmsub {
        fd: u8,
        fs: u8,
        ft: u8,
    },
    Abs {
        dest: u8,
        ft: u8,
        fs: u8,
    },
    /// n = fraction bits (0, 4, 12, 15).
    Ftoi {
        n: u8,
        dest: u8,
        ft: u8,
        fs: u8,
    },
    Itof {
        n: u8,
        dest: u8,
        ft: u8,
        fs: u8,
    },
    Clip {
        fs: u8,
        ft: u8,
    },
    Invalid(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cond {
    Always,
    Eq,
    Ne,
    Ltz,
    Gtz,
    Lez,
    Gez,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IOp {
    Add,
    Sub,
    And,
    Or,
}

/// Flag instructions on the clipping flag (imm24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FcOp {
    Eq,
    Set,
    And,
    Or,
}

/// Flag instructions on the status flag (imm12) / MAC flag (VI is).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlOp {
    Eq,
    And,
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lower {
    Nop,
    Lq {
        dest: u8,
        ft: u8,
        is: u8,
        imm: i16,
    },
    Sq {
        dest: u8,
        fs: u8,
        it: u8,
        imm: i16,
    },
    Ilw {
        dest: u8,
        it: u8,
        is: u8,
        imm: i16,
    },
    Isw {
        dest: u8,
        it: u8,
        is: u8,
        imm: i16,
    },
    Iaddiu {
        it: u8,
        is: u8,
        imm: u16,
    },
    Isubiu {
        it: u8,
        is: u8,
        imm: u16,
    },
    Fc {
        op: FcOp,
        imm: u32,
    },
    Fcget {
        it: u8,
    },
    Fs {
        op: FlOp,
        it: u8,
        imm: u16,
    },
    Fsset {
        imm: u16,
    },
    Fm {
        op: FlOp,
        it: u8,
        is: u8,
    },
    /// B / IBEQ / IBNE / IBLTZ / IBGTZ / IBLEZ / IBGEZ (imm11 in
    /// instruction pairs, relative to the next pair).
    Br {
        cond: Cond,
        it: u8,
        is: u8,
        imm: i16,
    },
    Bal {
        it: u8,
        imm: i16,
    },
    Jr {
        is: u8,
    },
    Jalr {
        it: u8,
        is: u8,
    },
    Ialu {
        op: IOp,
        id: u8,
        is: u8,
        it: u8,
    },
    Iaddi {
        it: u8,
        is: u8,
        imm: i16,
    },
    Move {
        dest: u8,
        ft: u8,
        fs: u8,
    },
    Mr32 {
        dest: u8,
        ft: u8,
        fs: u8,
    },
    Lqi {
        dest: u8,
        ft: u8,
        is: u8,
    },
    Sqi {
        dest: u8,
        fs: u8,
        it: u8,
    },
    Lqd {
        dest: u8,
        ft: u8,
        is: u8,
    },
    Sqd {
        dest: u8,
        fs: u8,
        it: u8,
    },
    Div {
        fs: u8,
        fsf: u8,
        ft: u8,
        ftf: u8,
    },
    Sqrt {
        ft: u8,
        ftf: u8,
    },
    Rsqrt {
        fs: u8,
        fsf: u8,
        ft: u8,
        ftf: u8,
    },
    Waitq,
    Mtir {
        it: u8,
        fs: u8,
        fsf: u8,
    },
    Mfir {
        dest: u8,
        ft: u8,
        is: u8,
    },
    Ilwr {
        dest: u8,
        it: u8,
        is: u8,
    },
    Iswr {
        dest: u8,
        it: u8,
        is: u8,
    },
    Rnext {
        dest: u8,
        ft: u8,
    },
    Rget {
        dest: u8,
        ft: u8,
    },
    Rinit {
        fs: u8,
        fsf: u8,
    },
    Rxor {
        fs: u8,
        fsf: u8,
    },
    Mfp {
        dest: u8,
        ft: u8,
    },
    Xtop {
        it: u8,
    },
    Xitop {
        it: u8,
    },
    Xgkick {
        is: u8,
    },
    Efu {
        op: Efu,
        fs: u8,
        fsf: u8,
    },
    Waitp,
    Invalid(u32),
}

#[inline]
fn dest(op: u32) -> u8 {
    ((op >> 21) & 0xF) as u8
}
#[inline]
fn ft(op: u32) -> u8 {
    ((op >> 16) & 0x1F) as u8
}
#[inline]
fn fs(op: u32) -> u8 {
    ((op >> 11) & 0x1F) as u8
}
#[inline]
fn fd(op: u32) -> u8 {
    ((op >> 6) & 0x1F) as u8
}
#[inline]
fn imm11(op: u32) -> i16 {
    (((op & 0x7FF) << 5) as u16 as i16) >> 5
}
#[inline]
fn fsf(op: u32) -> u8 {
    ((op >> 21) & 3) as u8
}
#[inline]
fn ftf(op: u32) -> u8 {
    ((op >> 23) & 3) as u8
}

/// Decodes an upper word (the I E M D T bits are ignored here).
pub fn decode_upper(op: u32) -> Upper {
    let (d, t, s, f) = (dest(op), ft(op), fs(op), fd(op));
    let bc = (op & 3) as u8;
    let ar = |op: Fmac, src: Src, acc: bool| Upper::Arith {
        op,
        src,
        acc,
        dest: d,
        fd: f,
        fs: s,
        ft: t,
    };
    match op & 0x3F {
        0x00..=0x03 => ar(Fmac::Add, Src::Bc(bc), false),
        0x04..=0x07 => ar(Fmac::Sub, Src::Bc(bc), false),
        0x08..=0x0B => ar(Fmac::Madd, Src::Bc(bc), false),
        0x0C..=0x0F => ar(Fmac::Msub, Src::Bc(bc), false),
        0x10..=0x13 => ar(Fmac::Max, Src::Bc(bc), false),
        0x14..=0x17 => ar(Fmac::Mini, Src::Bc(bc), false),
        0x18..=0x1B => ar(Fmac::Mul, Src::Bc(bc), false),
        0x1C => ar(Fmac::Mul, Src::Q, false),
        0x1D => ar(Fmac::Max, Src::I, false),
        0x1E => ar(Fmac::Mul, Src::I, false),
        0x1F => ar(Fmac::Mini, Src::I, false),
        0x20 => ar(Fmac::Add, Src::Q, false),
        0x21 => ar(Fmac::Madd, Src::Q, false),
        0x22 => ar(Fmac::Add, Src::I, false),
        0x23 => ar(Fmac::Madd, Src::I, false),
        0x24 => ar(Fmac::Sub, Src::Q, false),
        0x25 => ar(Fmac::Msub, Src::Q, false),
        0x26 => ar(Fmac::Sub, Src::I, false),
        0x27 => ar(Fmac::Msub, Src::I, false),
        0x28 => ar(Fmac::Add, Src::Ft, false),
        0x29 => ar(Fmac::Madd, Src::Ft, false),
        0x2A => ar(Fmac::Mul, Src::Ft, false),
        0x2B => ar(Fmac::Max, Src::Ft, false),
        0x2C => ar(Fmac::Sub, Src::Ft, false),
        0x2D => ar(Fmac::Msub, Src::Ft, false),
        0x2E => Upper::Opmsub {
            fd: f,
            fs: s,
            ft: t,
        },
        0x2F => ar(Fmac::Mini, Src::Ft, false),
        0x3C..=0x3F => {
            let code = ((op >> 6) & 0x1F) << 2 | (op & 3);
            match code {
                0x00..=0x03 => ar(Fmac::Add, Src::Bc(bc), true),
                0x04..=0x07 => ar(Fmac::Sub, Src::Bc(bc), true),
                0x08..=0x0B => ar(Fmac::Madd, Src::Bc(bc), true),
                0x0C..=0x0F => ar(Fmac::Msub, Src::Bc(bc), true),
                0x10..=0x13 => Upper::Itof {
                    n: [0, 4, 12, 15][bc as usize],
                    dest: d,
                    ft: t,
                    fs: s,
                },
                0x14..=0x17 => Upper::Ftoi {
                    n: [0, 4, 12, 15][bc as usize],
                    dest: d,
                    ft: t,
                    fs: s,
                },
                0x18..=0x1B => ar(Fmac::Mul, Src::Bc(bc), true),
                0x1C => ar(Fmac::Mul, Src::Q, true),
                0x1D => Upper::Abs {
                    dest: d,
                    ft: t,
                    fs: s,
                },
                0x1E => ar(Fmac::Mul, Src::I, true),
                0x1F => Upper::Clip { fs: s, ft: t },
                0x20 => ar(Fmac::Add, Src::Q, true),
                0x21 => ar(Fmac::Madd, Src::Q, true),
                0x22 => ar(Fmac::Add, Src::I, true),
                0x23 => ar(Fmac::Madd, Src::I, true),
                0x24 => ar(Fmac::Sub, Src::Q, true),
                0x25 => ar(Fmac::Msub, Src::Q, true),
                0x26 => ar(Fmac::Sub, Src::I, true),
                0x27 => ar(Fmac::Msub, Src::I, true),
                0x28 => ar(Fmac::Add, Src::Ft, true),
                0x29 => ar(Fmac::Madd, Src::Ft, true),
                0x2A => ar(Fmac::Mul, Src::Ft, true),
                0x2C => ar(Fmac::Sub, Src::Ft, true),
                0x2D => ar(Fmac::Msub, Src::Ft, true),
                0x2E => Upper::Opmula { fs: s, ft: t },
                0x2F => Upper::Nop,
                _ => Upper::Invalid(op),
            }
        }
        _ => Upper::Invalid(op),
    }
}

/// Decodes a lower word (not for pairs with the I bit set: there the
/// lower word is the immediate for I).
pub fn decode_lower(op: u32) -> Lower {
    let (d, t, s) = (dest(op), ft(op), fs(op));
    let imm = imm11(op);
    match op >> 25 {
        0x00 => Lower::Lq {
            dest: d,
            ft: t,
            is: s & 15,
            imm,
        },
        0x01 => Lower::Sq {
            dest: d,
            fs: s,
            it: t & 15,
            imm,
        },
        0x04 => Lower::Ilw {
            dest: d,
            it: t & 15,
            is: s & 15,
            imm,
        },
        0x05 => Lower::Isw {
            dest: d,
            it: t & 15,
            is: s & 15,
            imm,
        },
        0x08 => Lower::Iaddiu {
            it: t & 15,
            is: s & 15,
            imm: imm15(op),
        },
        0x09 => Lower::Isubiu {
            it: t & 15,
            is: s & 15,
            imm: imm15(op),
        },
        0x10 => Lower::Fc {
            op: FcOp::Eq,
            imm: op & 0xFF_FFFF,
        },
        0x11 => Lower::Fc {
            op: FcOp::Set,
            imm: op & 0xFF_FFFF,
        },
        0x12 => Lower::Fc {
            op: FcOp::And,
            imm: op & 0xFF_FFFF,
        },
        0x13 => Lower::Fc {
            op: FcOp::Or,
            imm: op & 0xFF_FFFF,
        },
        0x14 => Lower::Fs {
            op: FlOp::Eq,
            it: t & 15,
            imm: imm12(op),
        },
        0x15 => Lower::Fsset { imm: imm12(op) },
        0x16 => Lower::Fs {
            op: FlOp::And,
            it: t & 15,
            imm: imm12(op),
        },
        0x17 => Lower::Fs {
            op: FlOp::Or,
            it: t & 15,
            imm: imm12(op),
        },
        0x18 => Lower::Fm {
            op: FlOp::Eq,
            it: t & 15,
            is: s & 15,
        },
        0x1A => Lower::Fm {
            op: FlOp::And,
            it: t & 15,
            is: s & 15,
        },
        0x1B => Lower::Fm {
            op: FlOp::Or,
            it: t & 15,
            is: s & 15,
        },
        0x1C => Lower::Fcget { it: t & 15 },
        0x20 => Lower::Br {
            cond: Cond::Always,
            it: 0,
            is: 0,
            imm,
        },
        0x21 => Lower::Bal { it: t & 15, imm },
        0x24 => Lower::Jr { is: s & 15 },
        0x25 => Lower::Jalr { it: t & 15, is: s & 15 },
        0x28 => Lower::Br {
            cond: Cond::Eq,
            it: t & 15,
            is: s & 15,
            imm,
        },
        0x29 => Lower::Br {
            cond: Cond::Ne,
            it: t & 15,
            is: s & 15,
            imm,
        },
        0x2C => Lower::Br {
            cond: Cond::Ltz,
            it: 0,
            is: s & 15,
            imm,
        },
        0x2D => Lower::Br {
            cond: Cond::Gtz,
            it: 0,
            is: s & 15,
            imm,
        },
        0x2E => Lower::Br {
            cond: Cond::Lez,
            it: 0,
            is: s & 15,
            imm,
        },
        0x2F => Lower::Br {
            cond: Cond::Gez,
            it: 0,
            is: s & 15,
            imm,
        },
        0x40 => decode_lower_reg(op),
        _ => Lower::Invalid(op),
    }
}

#[inline]
fn imm15(op: u32) -> u16 {
    ((((op >> 21) & 0xF) << 11) | (op & 0x7FF)) as u16
}

#[inline]
fn imm12(op: u32) -> u16 {
    ((((op >> 21) & 1) << 11) | (op & 0x7FF)) as u16
}

/// The register form (lower opcode 0x40); bits 24-0 are shared with the
/// COP2 macro encodings of the same operations.
pub fn decode_lower_reg(op: u32) -> Lower {
    let (d, t, s) = (dest(op), ft(op), fs(op));
    let id = fd(op) & 15;
    match op & 0x3F {
        0x30 => Lower::Ialu {
            op: IOp::Add,
            id,
            is: s & 15,
            it: t & 15,
        },
        0x31 => Lower::Ialu {
            op: IOp::Sub,
            id,
            is: s & 15,
            it: t & 15,
        },
        0x32 => Lower::Iaddi {
            it: t & 15,
            is: s & 15,
            // This field encodes a signed immediate, not a VI register.
            imm: ((fd(op) << 3) as i8 >> 3) as i16,
        },
        0x34 => Lower::Ialu {
            op: IOp::And,
            id,
            is: s & 15,
            it: t & 15,
        },
        0x35 => Lower::Ialu {
            op: IOp::Or,
            id,
            is: s & 15,
            it: t & 15,
        },
        0x3C..=0x3F => {
            let code = ((op >> 6) & 0x1F) << 2 | (op & 3);
            let (fsf, ftf) = (fsf(op), ftf(op));
            let efu = |e: Efu| Lower::Efu { op: e, fs: s, fsf };
            match code {
                0x30 => Lower::Move {
                    dest: d,
                    ft: t,
                    fs: s,
                },
                0x31 => Lower::Mr32 {
                    dest: d,
                    ft: t,
                    fs: s,
                },
                0x34 => Lower::Lqi {
                    dest: d,
                    ft: t,
                    is: s & 15,
                },
                0x35 => Lower::Sqi {
                    dest: d,
                    fs: s,
                    it: t & 15,
                },
                0x36 => Lower::Lqd {
                    dest: d,
                    ft: t,
                    is: s & 15,
                },
                0x37 => Lower::Sqd {
                    dest: d,
                    fs: s,
                    it: t & 15,
                },
                0x38 => Lower::Div {
                    fs: s,
                    fsf,
                    ft: t,
                    ftf,
                },
                0x39 => Lower::Sqrt { ft: t, ftf },
                0x3A => Lower::Rsqrt {
                    fs: s,
                    fsf,
                    ft: t,
                    ftf,
                },
                0x3B => Lower::Waitq,
                0x3C => Lower::Mtir { it: t & 15, fs: s, fsf },
                0x3D => Lower::Mfir {
                    dest: d,
                    ft: t,
                    is: s & 15,
                },
                0x3E => Lower::Ilwr {
                    dest: d,
                    it: t & 15,
                    is: s & 15,
                },
                0x3F => Lower::Iswr {
                    dest: d,
                    it: t & 15,
                    is: s & 15,
                },
                0x40 => Lower::Rnext { dest: d, ft: t },
                0x41 => Lower::Rget { dest: d, ft: t },
                0x42 => Lower::Rinit { fs: s, fsf },
                0x43 => Lower::Rxor { fs: s, fsf },
                0x64 => Lower::Mfp { dest: d, ft: t },
                0x68 => Lower::Xtop { it: t & 15 },
                0x69 => Lower::Xitop { it: t & 15 },
                0x6C => Lower::Xgkick { is: s & 15 },
                0x70 => efu(Efu::Esadd),
                0x71 => efu(Efu::Ersadd),
                0x72 => efu(Efu::Eleng),
                0x73 => efu(Efu::Erleng),
                0x74 => efu(Efu::Eatanxy),
                0x75 => efu(Efu::Eatanxz),
                0x76 => efu(Efu::Esum),
                0x78 => efu(Efu::Esqrt),
                0x79 => efu(Efu::Ersqrt),
                0x7A => efu(Efu::Ercpr),
                0x7B => Lower::Waitp,
                0x7C => efu(Efu::Esin),
                0x7D => efu(Efu::Eatan),
                0x7E => efu(Efu::Eexp),
                _ => Lower::Invalid(op),
            }
        }
        _ => Lower::Invalid(op),
    }
}

/// Field mask bit of field index f (0 = x .. 3 = w), as in `dest`.
#[inline]
pub const fn fbit(f: u8) -> u8 {
    8 >> f
}
