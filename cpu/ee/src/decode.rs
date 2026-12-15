//! Instruction decoding: a 32-bit word becomes an [`Inst`] (operation +
//! fields). Decoding is separate from execution so a block cache or a
//! recompiler can decode once and run many times.
//!
//! Encodings: EE Core Instruction Set Manual (MIPS III / IV subset, the
//! EE-specific SPECIAL / REGIMM additions, the MMI space under opcode
//! 0x1C, COP0 / COP1 / COP2).

/// Operand layout, used by the disassembler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// `rd, rs, rt`
    RdRsRt,
    /// `rd, rt, rs` (variable shifts)
    RdRtRs,
    /// `rd, rt, sa`
    RdRtSa,
    /// `rd, rt`
    RdRt,
    /// `rd, rs`
    RdRs,
    /// `rs, rt`
    RsRt,
    /// `rd`
    Rd,
    /// `rs`
    Rs,
    /// `rd, rs` with rd omitted when it is r31 (jalr)
    Jalr,
    /// `rt, rs, imm`
    RtRsImm,
    /// `rt, imm` (lui)
    RtImm,
    /// `rs, imm`
    RsImm,
    /// `rs, rt, target`
    Br2,
    /// `rs, target`
    Br1,
    /// `target` (coprocessor condition branches)
    Br0,
    /// `target` (j / jal)
    Jump,
    /// `rt, offset(rs)`
    Mem,
    /// `ft, offset(rs)` (FPU register)
    MemF,
    /// `vf, offset(rs)` (VU0 register)
    MemV,
    /// `op, offset(rs)` (cache)
    Cache,
    /// `hint, offset(rs)` (pref)
    Pref,
    /// `code`
    Code,
    /// no operands
    None,
    /// `rt, cop0 reg`
    Cop0,
    /// `rt, fs`
    MovF,
    /// `rt, fcr`
    MovFc,
    /// `fd, fs, ft`
    FdFsFt,
    /// `fd, fs`
    FdFs,
    /// `fs, ft`
    FsFt,
    /// `fd, ft`
    FdFt,
    /// `rt, vf` (qmfc2 / qmtc2)
    MovV,
    /// `rt, vi` (cfc2 / ctc2)
    MovVc,
    /// COP2 macro operation (raw)
    Cop2,
    /// `rd` with the PMFHL format in the sa field
    Pmfhl,
    /// `rs` with the PMTHL format
    Pmthl,
    /// raw word
    Invalid,
}

macro_rules! ops {
    ($($v:ident = $n:literal, $f:ident;)*) => {
        /// Every operation the EE Core decodes.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Op { $($v),* }
        impl Op {
            /// Assembler mnemonic.
            pub fn name(self) -> &'static str {
                match self { $(Op::$v => $n),* }
            }
            /// Operand layout.
            pub fn form(self) -> Form {
                match self { $(Op::$v => Form::$f),* }
            }
        }
    };
}

ops! {
    // SPECIAL
    Sll = "sll", RdRtSa; Srl = "srl", RdRtSa; Sra = "sra", RdRtSa;
    Sllv = "sllv", RdRtRs; Srlv = "srlv", RdRtRs; Srav = "srav", RdRtRs;
    Jr = "jr", Rs; Jalr = "jalr", Jalr; Movz = "movz", RdRsRt; Movn = "movn", RdRsRt;
    Syscall = "syscall", Code; Break = "break", Code; Sync = "sync", None;
    Mfhi = "mfhi", Rd; Mthi = "mthi", Rs; Mflo = "mflo", Rd; Mtlo = "mtlo", Rs;
    Dsllv = "dsllv", RdRtRs; Dsrlv = "dsrlv", RdRtRs; Dsrav = "dsrav", RdRtRs;
    Mult = "mult", RdRsRt; Multu = "multu", RdRsRt; Div = "div", RsRt; Divu = "divu", RsRt;
    Add = "add", RdRsRt; Addu = "addu", RdRsRt; Sub = "sub", RdRsRt; Subu = "subu", RdRsRt;
    And = "and", RdRsRt; Or = "or", RdRsRt; Xor = "xor", RdRsRt; Nor = "nor", RdRsRt;
    Mfsa = "mfsa", Rd; Mtsa = "mtsa", Rs; Slt = "slt", RdRsRt; Sltu = "sltu", RdRsRt;
    Dadd = "dadd", RdRsRt; Daddu = "daddu", RdRsRt; Dsub = "dsub", RdRsRt; Dsubu = "dsubu", RdRsRt;
    Tge = "tge", RsRt; Tgeu = "tgeu", RsRt; Tlt = "tlt", RsRt; Tltu = "tltu", RsRt;
    Teq = "teq", RsRt; Tne = "tne", RsRt;
    Dsll = "dsll", RdRtSa; Dsrl = "dsrl", RdRtSa; Dsra = "dsra", RdRtSa;
    Dsll32 = "dsll32", RdRtSa; Dsrl32 = "dsrl32", RdRtSa; Dsra32 = "dsra32", RdRtSa;
    // REGIMM
    Bltz = "bltz", Br1; Bgez = "bgez", Br1; Bltzl = "bltzl", Br1; Bgezl = "bgezl", Br1;
    Tgei = "tgei", RsImm; Tgeiu = "tgeiu", RsImm; Tlti = "tlti", RsImm; Tltiu = "tltiu", RsImm;
    Teqi = "teqi", RsImm; Tnei = "tnei", RsImm;
    Bltzal = "bltzal", Br1; Bgezal = "bgezal", Br1; Bltzall = "bltzall", Br1; Bgezall = "bgezall", Br1;
    Mtsab = "mtsab", RsImm; Mtsah = "mtsah", RsImm;
    // main opcodes
    J = "j", Jump; Jal = "jal", Jump; Beq = "beq", Br2; Bne = "bne", Br2;
    Blez = "blez", Br1; Bgtz = "bgtz", Br1;
    Addi = "addi", RtRsImm; Addiu = "addiu", RtRsImm; Slti = "slti", RtRsImm; Sltiu = "sltiu", RtRsImm;
    Andi = "andi", RtRsImm; Ori = "ori", RtRsImm; Xori = "xori", RtRsImm; Lui = "lui", RtImm;
    Beql = "beql", Br2; Bnel = "bnel", Br2; Blezl = "blezl", Br1; Bgtzl = "bgtzl", Br1;
    Daddi = "daddi", RtRsImm; Daddiu = "daddiu", RtRsImm;
    Ldl = "ldl", Mem; Ldr = "ldr", Mem; Lq = "lq", Mem; Sq = "sq", Mem;
    Lb = "lb", Mem; Lh = "lh", Mem; Lwl = "lwl", Mem; Lw = "lw", Mem; Lbu = "lbu", Mem;
    Lhu = "lhu", Mem; Lwr = "lwr", Mem; Lwu = "lwu", Mem;
    Sb = "sb", Mem; Sh = "sh", Mem; Swl = "swl", Mem; Sw = "sw", Mem;
    Sdl = "sdl", Mem; Sdr = "sdr", Mem; Swr = "swr", Mem; Cache = "cache", Cache;
    Lwc1 = "lwc1", MemF; Pref = "pref", Pref; Lqc2 = "lqc2", MemV; Ld = "ld", Mem;
    Swc1 = "swc1", MemF; Sqc2 = "sqc2", MemV; Sd = "sd", Mem;
    // COP0
    Mfc0 = "mfc0", Cop0; Mtc0 = "mtc0", Cop0;
    Bc0f = "bc0f", Br0; Bc0t = "bc0t", Br0; Bc0fl = "bc0fl", Br0; Bc0tl = "bc0tl", Br0;
    Tlbr = "tlbr", None; Tlbwi = "tlbwi", None; Tlbwr = "tlbwr", None; Tlbp = "tlbp", None;
    Eret = "eret", None; Ei = "ei", None; Di = "di", None;
    // COP1
    Mfc1 = "mfc1", MovF; Cfc1 = "cfc1", MovFc; Mtc1 = "mtc1", MovF; Ctc1 = "ctc1", MovFc;
    Bc1f = "bc1f", Br0; Bc1t = "bc1t", Br0; Bc1fl = "bc1fl", Br0; Bc1tl = "bc1tl", Br0;
    AddS = "add.s", FdFsFt; SubS = "sub.s", FdFsFt; MulS = "mul.s", FdFsFt; DivS = "div.s", FdFsFt;
    SqrtS = "sqrt.s", FdFt; AbsS = "abs.s", FdFs; MovS = "mov.s", FdFs; NegS = "neg.s", FdFs;
    RsqrtS = "rsqrt.s", FdFsFt;
    AddaS = "adda.s", FsFt; SubaS = "suba.s", FsFt; MulaS = "mula.s", FsFt;
    MaddS = "madd.s", FdFsFt; MsubS = "msub.s", FdFsFt; MaddaS = "madda.s", FsFt; MsubaS = "msuba.s", FsFt;
    CvtWS = "cvt.w.s", FdFs; MaxS = "max.s", FdFsFt; MinS = "min.s", FdFsFt;
    CF = "c.f.s", FsFt; CEq = "c.eq.s", FsFt; CLt = "c.lt.s", FsFt; CLe = "c.le.s", FsFt;
    CvtSW = "cvt.s.w", FdFs;
    // COP2 (VU0 macro mode)
    Qmfc2 = "qmfc2", MovV; Cfc2 = "cfc2", MovVc; Qmtc2 = "qmtc2", MovV; Ctc2 = "ctc2", MovVc;
    Bc2f = "bc2f", Br0; Bc2t = "bc2t", Br0; Bc2fl = "bc2fl", Br0; Bc2tl = "bc2tl", Br0;
    Cop2 = "cop2", Cop2;
    // MMI: direct
    Madd = "madd", RdRsRt; Maddu = "maddu", RdRsRt; Plzcw = "plzcw", RdRs;
    Mfhi1 = "mfhi1", Rd; Mthi1 = "mthi1", Rs; Mflo1 = "mflo1", Rd; Mtlo1 = "mtlo1", Rs;
    Mult1 = "mult1", RdRsRt; Multu1 = "multu1", RdRsRt; Div1 = "div1", RsRt; Divu1 = "divu1", RsRt;
    Madd1 = "madd1", RdRsRt; Maddu1 = "maddu1", RdRsRt;
    Pmfhl = "pmfhl", Pmfhl; Pmthl = "pmthl", Pmthl;
    Psllh = "psllh", RdRtSa; Psrlh = "psrlh", RdRtSa; Psrah = "psrah", RdRtSa;
    Psllw = "psllw", RdRtSa; Psrlw = "psrlw", RdRtSa; Psraw = "psraw", RdRtSa;
    // MMI0
    Paddw = "paddw", RdRsRt; Psubw = "psubw", RdRsRt; Pcgtw = "pcgtw", RdRsRt; Pmaxw = "pmaxw", RdRsRt;
    Paddh = "paddh", RdRsRt; Psubh = "psubh", RdRsRt; Pcgth = "pcgth", RdRsRt; Pmaxh = "pmaxh", RdRsRt;
    Paddb = "paddb", RdRsRt; Psubb = "psubb", RdRsRt; Pcgtb = "pcgtb", RdRsRt;
    Paddsw = "paddsw", RdRsRt; Psubsw = "psubsw", RdRsRt; Pextlw = "pextlw", RdRsRt; Ppacw = "ppacw", RdRsRt;
    Paddsh = "paddsh", RdRsRt; Psubsh = "psubsh", RdRsRt; Pextlh = "pextlh", RdRsRt; Ppach = "ppach", RdRsRt;
    Paddsb = "paddsb", RdRsRt; Psubsb = "psubsb", RdRsRt; Pextlb = "pextlb", RdRsRt; Ppacb = "ppacb", RdRsRt;
    Pext5 = "pext5", RdRt; Ppac5 = "ppac5", RdRt;
    // MMI1
    Pabsw = "pabsw", RdRt; Pceqw = "pceqw", RdRsRt; Pminw = "pminw", RdRsRt; Padsbh = "padsbh", RdRsRt;
    Pabsh = "pabsh", RdRt; Pceqh = "pceqh", RdRsRt; Pminh = "pminh", RdRsRt; Pceqb = "pceqb", RdRsRt;
    Padduw = "padduw", RdRsRt; Psubuw = "psubuw", RdRsRt; Pextuw = "pextuw", RdRsRt;
    Padduh = "padduh", RdRsRt; Psubuh = "psubuh", RdRsRt; Pextuh = "pextuh", RdRsRt;
    Paddub = "paddub", RdRsRt; Psubub = "psubub", RdRsRt; Pextub = "pextub", RdRsRt; Qfsrv = "qfsrv", RdRsRt;
    // MMI2
    Pmaddw = "pmaddw", RdRsRt; Psllvw = "psllvw", RdRtRs; Psrlvw = "psrlvw", RdRtRs; Pmsubw = "pmsubw", RdRsRt;
    Pmfhi = "pmfhi", Rd; Pmflo = "pmflo", Rd; Pinth = "pinth", RdRsRt; Pmultw = "pmultw", RdRsRt;
    Pdivw = "pdivw", RsRt; Pcpyld = "pcpyld", RdRsRt; Pmaddh = "pmaddh", RdRsRt; Phmadh = "phmadh", RdRsRt;
    Pand = "pand", RdRsRt; Pxor = "pxor", RdRsRt; Pmsubh = "pmsubh", RdRsRt; Phmsbh = "phmsbh", RdRsRt;
    Pexeh = "pexeh", RdRt; Prevh = "prevh", RdRt; Pmulth = "pmulth", RdRsRt; Pdivbw = "pdivbw", RsRt;
    Pexew = "pexew", RdRt; Prot3w = "prot3w", RdRt;
    // MMI3
    Pmadduw = "pmadduw", RdRsRt; Psravw = "psravw", RdRtRs; Pmthi = "pmthi", Rs; Pmtlo = "pmtlo", Rs;
    Pinteh = "pinteh", RdRsRt; Pmultuw = "pmultuw", RdRsRt; Pdivuw = "pdivuw", RsRt; Pcpyud = "pcpyud", RdRsRt;
    Por = "por", RdRsRt; Pnor = "pnor", RdRsRt; Pexch = "pexch", RdRt; Pcpyh = "pcpyh", RdRt; Pexcw = "pexcw", RdRt;
    // anything else: Reserved Instruction exception
    Invalid = "invalid", Invalid;
}

/// A decoded instruction. Field meaning depends on the operation:
/// FPU ops use `rt` = ft, `rd` = fs, `sa` = fd; `imm` is the sign-extended
/// 16-bit immediate, the 26-bit jump index, the 20-bit SYSCALL / BREAK
/// code, or the CACHE operation (= `rt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst {
    pub op: Op,
    pub rs: u8,
    pub rt: u8,
    pub rd: u8,
    pub sa: u8,
    pub imm: u32,
    pub raw: u32,
}

/// Decodes one instruction word.
pub fn decode(raw: u32) -> Inst {
    let rs = ((raw >> 21) & 31) as u8;
    let rt = ((raw >> 16) & 31) as u8;
    let rd = ((raw >> 11) & 31) as u8;
    let sa = ((raw >> 6) & 31) as u8;
    let funct = raw & 0x3F;
    let simm = raw as u16 as i16 as i32 as u32;
    let mut imm = simm;
    use Op::*;
    let op = match raw >> 26 {
        0x00 => {
            if matches!(funct, 0x0C | 0x0D) {
                imm = (raw >> 6) & 0xF_FFFF;
            }
            match funct {
                0x00 => Sll,
                0x02 => Srl,
                0x03 => Sra,
                0x04 => Sllv,
                0x06 => Srlv,
                0x07 => Srav,
                0x08 => Jr,
                0x09 => Jalr,
                0x0A => Movz,
                0x0B => Movn,
                0x0C => Syscall,
                0x0D => Break,
                0x0F => Sync,
                0x10 => Mfhi,
                0x11 => Mthi,
                0x12 => Mflo,
                0x13 => Mtlo,
                0x14 => Dsllv,
                0x16 => Dsrlv,
                0x17 => Dsrav,
                0x18 => Mult,
                0x19 => Multu,
                0x1A => Div,
                0x1B => Divu,
                0x20 => Add,
                0x21 => Addu,
                0x22 => Sub,
                0x23 => Subu,
                0x24 => And,
                0x25 => Or,
                0x26 => Xor,
                0x27 => Nor,
                0x28 => Mfsa,
                0x29 => Mtsa,
                0x2A => Slt,
                0x2B => Sltu,
                0x2C => Dadd,
                0x2D => Daddu,
                0x2E => Dsub,
                0x2F => Dsubu,
                0x30 => Tge,
                0x31 => Tgeu,
                0x32 => Tlt,
                0x33 => Tltu,
                0x34 => Teq,
                0x36 => Tne,
                0x38 => Dsll,
                0x3A => Dsrl,
                0x3B => Dsra,
                0x3C => Dsll32,
                0x3E => Dsrl32,
                0x3F => Dsra32,
                _ => Invalid,
            }
        }
        0x01 => match rt {
            0x00 => Bltz,
            0x01 => Bgez,
            0x02 => Bltzl,
            0x03 => Bgezl,
            0x08 => Tgei,
            0x09 => Tgeiu,
            0x0A => Tlti,
            0x0B => Tltiu,
            0x0C => Teqi,
            0x0E => Tnei,
            0x10 => Bltzal,
            0x11 => Bgezal,
            0x12 => Bltzall,
            0x13 => Bgezall,
            0x18 => Mtsab,
            0x19 => Mtsah,
            _ => Invalid,
        },
        0x02 | 0x03 => {
            imm = raw & 0x03FF_FFFF;
            if raw >> 26 == 2 { J } else { Jal }
        }
        0x04 => Beq,
        0x05 => Bne,
        0x06 => Blez,
        0x07 => Bgtz,
        0x08 => Addi,
        0x09 => Addiu,
        0x0A => Slti,
        0x0B => Sltiu,
        0x0C => Andi,
        0x0D => Ori,
        0x0E => Xori,
        0x0F => Lui,
        0x10 => match rs {
            0x00 => Mfc0,
            0x04 => Mtc0,
            0x08 => match rt {
                0 => Bc0f,
                1 => Bc0t,
                2 => Bc0fl,
                3 => Bc0tl,
                _ => Invalid,
            },
            0x10 => match funct {
                0x01 => Tlbr,
                0x02 => Tlbwi,
                0x06 => Tlbwr,
                0x08 => Tlbp,
                0x18 => Eret,
                0x38 => Ei,
                0x39 => Di,
                _ => Invalid,
            },
            _ => Invalid,
        },
        0x11 => match rs {
            0x00 => Mfc1,
            0x02 => Cfc1,
            0x04 => Mtc1,
            0x06 => Ctc1,
            0x08 => match rt {
                0 => Bc1f,
                1 => Bc1t,
                2 => Bc1fl,
                3 => Bc1tl,
                _ => Invalid,
            },
            0x10 => match funct {
                0x00 => AddS,
                0x01 => SubS,
                0x02 => MulS,
                0x03 => DivS,
                0x04 => SqrtS,
                0x05 => AbsS,
                0x06 => MovS,
                0x07 => NegS,
                0x16 => RsqrtS,
                0x18 => AddaS,
                0x19 => SubaS,
                0x1A => MulaS,
                0x1C => MaddS,
                0x1D => MsubS,
                0x1E => MaddaS,
                0x1F => MsubaS,
                0x24 => CvtWS,
                0x28 => MaxS,
                0x29 => MinS,
                0x30 => CF,
                0x32 => CEq,
                0x34 => CLt,
                0x36 => CLe,
                _ => Invalid,
            },
            0x14 if funct == 0x20 => CvtSW,
            _ => Invalid,
        },
        0x12 => match rs {
            0x01 => Qmfc2,
            0x02 => Cfc2,
            0x05 => Qmtc2,
            0x06 => Ctc2,
            0x08 => match rt {
                0 => Bc2f,
                1 => Bc2t,
                2 => Bc2fl,
                3 => Bc2tl,
                _ => Invalid,
            },
            x if x & 0x10 != 0 => Cop2,
            _ => Invalid,
        },
        0x14 => Beql,
        0x15 => Bnel,
        0x16 => Blezl,
        0x17 => Bgtzl,
        0x18 => Daddi,
        0x19 => Daddiu,
        0x1A => Ldl,
        0x1B => Ldr,
        0x1C => decode_mmi(raw, funct, sa),
        0x1E => Lq,
        0x1F => Sq,
        0x20 => Lb,
        0x21 => Lh,
        0x22 => Lwl,
        0x23 => Lw,
        0x24 => Lbu,
        0x25 => Lhu,
        0x26 => Lwr,
        0x27 => Lwu,
        0x28 => Sb,
        0x29 => Sh,
        0x2A => Swl,
        0x2B => Sw,
        0x2C => Sdl,
        0x2D => Sdr,
        0x2E => Swr,
        0x2F => {
            imm = simm;
            Cache
        }
        0x31 => Lwc1,
        0x33 => Pref,
        0x36 => Lqc2,
        0x37 => Ld,
        0x39 => Swc1,
        0x3E => Sqc2,
        0x3F => Sd,
        _ => Invalid,
    };
    Inst {
        op,
        rs,
        rt,
        rd,
        sa,
        imm,
        raw,
    }
}

fn decode_mmi(_raw: u32, funct: u32, sa: u8) -> Op {
    use Op::*;
    match funct {
        0x00 => Madd,
        0x01 => Maddu,
        0x04 => Plzcw,
        0x08 => match sa {
            0 => Paddw,
            1 => Psubw,
            2 => Pcgtw,
            3 => Pmaxw,
            4 => Paddh,
            5 => Psubh,
            6 => Pcgth,
            7 => Pmaxh,
            8 => Paddb,
            9 => Psubb,
            10 => Pcgtb,
            16 => Paddsw,
            17 => Psubsw,
            18 => Pextlw,
            19 => Ppacw,
            20 => Paddsh,
            21 => Psubsh,
            22 => Pextlh,
            23 => Ppach,
            24 => Paddsb,
            25 => Psubsb,
            26 => Pextlb,
            27 => Ppacb,
            30 => Pext5,
            31 => Ppac5,
            _ => Invalid,
        },
        0x09 => match sa {
            0 => Pmaddw,
            2 => Psllvw,
            3 => Psrlvw,
            4 => Pmsubw,
            8 => Pmfhi,
            9 => Pmflo,
            10 => Pinth,
            12 => Pmultw,
            13 => Pdivw,
            14 => Pcpyld,
            16 => Pmaddh,
            17 => Phmadh,
            18 => Pand,
            19 => Pxor,
            20 => Pmsubh,
            21 => Phmsbh,
            26 => Pexeh,
            27 => Prevh,
            28 => Pmulth,
            29 => Pdivbw,
            30 => Pexew,
            31 => Prot3w,
            _ => Invalid,
        },
        0x10 => Mfhi1,
        0x11 => Mthi1,
        0x12 => Mflo1,
        0x13 => Mtlo1,
        0x18 => Mult1,
        0x19 => Multu1,
        0x1A => Div1,
        0x1B => Divu1,
        0x20 => Madd1,
        0x21 => Maddu1,
        0x28 => match sa {
            1 => Pabsw,
            2 => Pceqw,
            3 => Pminw,
            4 => Padsbh,
            5 => Pabsh,
            6 => Pceqh,
            7 => Pminh,
            10 => Pceqb,
            16 => Padduw,
            17 => Psubuw,
            18 => Pextuw,
            20 => Padduh,
            21 => Psubuh,
            22 => Pextuh,
            24 => Paddub,
            25 => Psubub,
            26 => Pextub,
            27 => Qfsrv,
            _ => Invalid,
        },
        0x29 => match sa {
            0 => Pmadduw,
            3 => Psravw,
            8 => Pmthi,
            9 => Pmtlo,
            10 => Pinteh,
            12 => Pmultuw,
            13 => Pdivuw,
            14 => Pcpyud,
            18 => Por,
            19 => Pnor,
            26 => Pexch,
            27 => Pcpyh,
            30 => Pexcw,
            _ => Invalid,
        },
        0x30 if sa <= 4 => Pmfhl,
        0x31 if sa == 0 => Pmthl,
        0x34 => Psllh,
        0x36 => Psrlh,
        0x37 => Psrah,
        0x3C => Psllw,
        0x3E => Psrlw,
        0x3F => Psraw,
        _ => Invalid,
    }
}

impl Op {
    /// The instruction ends a basic block (branch / jump / ERET /
    /// SYSCALL / BREAK): a block cache stops decoding after it (and after
    /// its delay slot for the branches and jumps).
    pub fn ends_block(self) -> bool {
        use Op::*;
        matches!(
            self,
            J | Jal
                | Jr
                | Jalr
                | Beq
                | Bne
                | Blez
                | Bgtz
                | Beql
                | Bnel
                | Blezl
                | Bgtzl
                | Bltz
                | Bgez
                | Bltzl
                | Bgezl
                | Bltzal
                | Bgezal
                | Bltzall
                | Bgezall
                | Bc0f
                | Bc0t
                | Bc0fl
                | Bc0tl
                | Bc1f
                | Bc1t
                | Bc1fl
                | Bc1tl
                | Bc2f
                | Bc2t
                | Bc2fl
                | Bc2tl
                | Eret
                | Syscall
                | Break
        )
    }
}
