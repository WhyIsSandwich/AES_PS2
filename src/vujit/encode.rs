//! The AVX / AVX-512 encodings [`super::swift`] needs and the assembler
//! macro does not know: masked lanes, XMM16 - 31 and broadcast operands.
use super::*;

/// The last operand of an instruction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Rm {
    R(u8),
    /// `[base + index * 2^scale + disp]`
    M { base: u8, index: Option<(u8, u8)>, disp: i32 },
    /// One dword at `[base + disp]`, taken for every lane.
    B { base: u8, disp: i32 },
}

/// An instruction: opcode map (1: 0F, 2: 0F38, 3: 0F3A), mandatory prefix
/// (0: none, 1: 66, 2: F3, 3: F2), W and opcode.
#[derive(Clone, Copy)]
pub(super) struct Op {
    map: u8,
    pp: u8,
    w: u8,
    code: u8,
    /// Which of the two encodings exist with this meaning.
    vex: bool,
    evex: bool,
    /// Bytes a memory operand has at 128 bits, for the short displacement.
    size: i32,
}
const fn op(map: u8, pp: u8, w: u8, code: u8) -> Op { Op { map, pp, w, code, vex: true, evex: true, size: 16 } }
const fn wide(map: u8, pp: u8, w: u8, code: u8) -> Op { Op { vex: false, ..op(map, pp, w, code) } }
const fn old(map: u8, pp: u8, code: u8) -> Op { Op { evex: false, ..op(map, pp, 0, code) } }

pub(super) const LOAD: Op = op(1, 0, 0, 0x10); // vmovups
pub(super) const STORE: Op = op(1, 0, 0, 0x11);
pub(super) const MOVE: Op = op(1, 0, 0, 0x28); // vmovaps
pub(super) const ADD: Op = op(1, 0, 0, 0x58);
pub(super) const MUL: Op = op(1, 0, 0, 0x59);
pub(super) const SUB: Op = op(1, 0, 0, 0x5c);
pub(super) const FROM_INT: Op = op(1, 0, 0, 0x5b); // vcvtdq2ps
pub(super) const TO_INT: Op = op(1, 2, 0, 0x5b); // vcvttps2dq
pub(super) const SIGNS: Op = old(1, 0, 0x50); // vmovmskps
pub(super) const PERMUTE: Op = op(3, 1, 0, 0x04); // vpermilps, immediate
pub(super) const SPREAD: Op = Op { size: 4, ..op(2, 1, 0, 0x18) }; // vbroadcastss
pub(super) const ADD_D: Op = op(1, 1, 0, 0xfe);
pub(super) const MAX_U: Op = op(2, 1, 0, 0x3f);
pub(super) const MAX_D: Op = op(2, 1, 0, 0x3d);
pub(super) const MIN_D: Op = op(2, 1, 0, 0x39);
pub(super) const EQUAL_D: Op = old(1, 1, 0x76);
pub(super) const GREATER_D: Op = old(1, 1, 0x66); // vpcmpgtd
pub(super) const UNPACK_LOW: Op = op(1, 1, 0, 0x62);
pub(super) const UNPACK_HIGH: Op = op(1, 1, 0, 0x6a);
pub(super) const SHIFT_D: Op = op(1, 1, 0, 0x72); // vpsrad with /4
pub(super) const XOR: Op = old(1, 1, 0xef);
pub(super) const XOR_D: Op = wide(1, 1, 0, 0xef);
pub(super) const AND_D: Op = wide(1, 1, 0, 0xdb);
pub(super) const AND_NOT_D: Op = wide(1, 1, 0, 0xdf);
pub(super) const LOGIC: Op = wide(3, 1, 0, 0x25); // vpternlogd
pub(super) const PACK_D: Op = op(1, 1, 0, 0x6b); // vpackssdw
pub(super) const PACK_W: Op = op(1, 1, 0, 0x63); // vpacksswb
pub(super) const BYTES: Op = old(1, 1, 0xd7); // vpmovmskb
pub(super) const TO_GPR: Op = op(1, 1, 0, 0x7e); // vmovd r32, xmm
pub(super) const LANE: Op = Op { size: 4, ..op(3, 1, 0, 0x17) }; // vextractps
pub(super) const WORD: Op = op(1, 1, 0, 0xc5); // vpextrw r32, xmm
pub(super) const SPREAD_GPR: Op = wide(2, 1, 0, 0x7c); // vpbroadcastd
pub(super) const LOAD_Q: Op = wide(1, 2, 1, 0x6f); // vmovdqu64
pub(super) const STORE_Q: Op = wide(1, 2, 1, 0x7f);
pub(super) const MAX_Q: Op = wide(2, 1, 1, 0x3f); // vpmaxuq
pub(super) const SUB_Q: Op = wide(1, 1, 1, 0xfb);
pub(super) const SPREAD_GPR_Q: Op = wide(2, 1, 1, 0x7c);
pub(super) const COMPARE_Q: Op = wide(3, 1, 1, 0x1e); // vpcmpuq

/// What else an instruction carries: a lane mask (0: none) that keeps or
/// clears the other lanes, the vector length (0: 128, 1: 256 bits, 2: 512
/// bits without exceptions, rounding toward zero where it rounds), and an
/// immediate.
#[derive(Clone, Copy, Default)]
pub(super) struct With { pub k: u8, pub clear: bool, pub len: u8, pub imm: Option<u8> }

pub(super) fn imm(v: u8) -> With { With { imm: Some(v), ..With::default() } }
pub(super) fn lanes(k: u8) -> With { With { k, ..With::default() } }
pub(super) fn only(k: u8) -> With { With { k, clear: k != 0, ..With::default() } }

/// `op reg, v, rm`. A two-operand instruction passes `v` = 0.
pub(super) fn put(a: &mut Assembler, op: Op, reg: u8, v: u8, rm: Rm, with: With) {
    let (b, x, spread) = match rm {
        Rm::R(r) => (r, 0, false),
        Rm::M { base, index, .. } => (base, index.map_or(0, |i| i.0), false),
        Rm::B { base, .. } => (base, 0, true),
    };
    let disp = match rm { Rm::M { disp, .. } | Rm::B { disp, .. } => disp, Rm::R(_) => 0 };
    // EVEX scales a byte displacement by the operand size.
    let unit = if spread { 4 } else if op.size == 16 { 16 << with.len } else { op.size };
    let near = disp % unit == 0 && (-128..128).contains(&(disp / unit));
    let short = (-128..128).contains(&disp);
    let evex = !op.vex || with.k != 0 || spread || with.len != 0 || reg > 15 || v > 15 || b > 15
        || op.evex && near && !short;
    assert!(if evex { op.evex } else { op.vex }, "no such encoding: opcode {:02x}", op.code);
    if evex {
        let high = if matches!(rm, Rm::R(_)) { !b >> 4 & 1 } else { !x >> 3 & 1 };
        // Register operands at 512 bits: embedded rounding toward zero.
        let (long, bit) = if with.len == 2 { (3, true) } else { (with.len, spread) };
        a.extend([0x62,
            (!reg >> 3 & 1) << 7 | high << 6 | (!b >> 3 & 1) << 5 | (!reg >> 4 & 1) << 4 | op.map,
            op.w << 7 | (!v & 15) << 3 | 4 | op.pp,
            (with.clear as u8) << 7 | long << 5 | (bit as u8) << 4 | (!v >> 4 & 1) << 3 | with.k]);
    } else if op.map == 1 && op.w == 0 && b < 8 && x < 8 {
        a.extend([0xc5, (!reg >> 3 & 1) << 7 | (!v & 15) << 3 | op.pp]);
    } else {
        a.extend([0xc4, (!reg >> 3 & 1) << 7 | (!x >> 3 & 1) << 6 | (!b >> 3 & 1) << 5 | op.map,
            op.w << 7 | (!v & 15) << 3 | op.pp]);
    }
    a.push(op.code);
    let field = (reg & 7) << 3;
    match rm {
        Rm::R(r) => a.push(0xc0 | field | r & 7),
        Rm::M { base, .. } | Rm::B { base, .. } => {
            let index = if let Rm::M { index, .. } = rm { index } else { None };
            let (mode, bytes) = match () {
                _ if disp == 0 && base & 7 != 5 => (0, 0),
                _ if evex && near => (0x40, 1),
                _ if !evex && short => (0x40, 1),
                _ => (0x80, 4),
            };
            if index.is_some() || base & 7 == 4 {
                let (i, scale) = index.unwrap_or((4, 0));
                a.extend([mode | field | 4, scale << 6 | (i & 7) << 3 | base & 7]);
            } else {
                a.push(mode | field | base & 7);
            }
            match bytes {
                1 => a.push((if evex { disp / unit } else { disp }) as u8),
                4 => a.extend(disp.to_le_bytes()),
                _ => {}
            }
        }
    }
    if let Some(i) = with.imm { a.push(i); }
}
