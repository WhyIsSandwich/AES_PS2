//! Disassembly for debugging, in the manual's mnemonic style
//! ("ADDx.xyz VF01, VF02, VF03x").

use crate::decode::{Cond, FcOp, FlOp, Fmac, IOp, Lower, Src, Upper, decode_lower, decode_upper};
use crate::{D_BIT, E_BIT, I_BIT, M_BIT, T_BIT};

const F: [char; 4] = ['x', 'y', 'z', 'w'];

fn dest(d: u8) -> String {
    (0..4)
        .filter(|&f| d & (8 >> f) != 0)
        .map(|f| F[f])
        .collect()
}

fn vf(r: u8) -> String {
    format!("VF{r:02}")
}

fn vi(r: u8) -> String {
    format!("VI{r:02}")
}

/// Disassembles an upper word (with its I / E / M / D / T bits).
pub fn disasm_upper(op: u32) -> String {
    let mut s = match decode_upper(op) {
        Upper::Nop => "NOP".to_string(),
        Upper::Arith {
            op: o,
            src,
            acc,
            dest: d,
            fd,
            fs,
            ft,
        } => {
            let name = match o {
                Fmac::Add => "ADD",
                Fmac::Sub => "SUB",
                Fmac::Madd => "MADD",
                Fmac::Msub => "MSUB",
                Fmac::Mul => "MUL",
                Fmac::Max => "MAX",
                Fmac::Mini => "MINI",
            };
            let a = if acc { "A" } else { "" };
            let (suffix, second) = match src {
                Src::Ft => (String::new(), vf(ft)),
                Src::Bc(c) => (
                    F[c as usize].to_string(),
                    format!("{}{}", vf(ft), F[c as usize]),
                ),
                Src::Q => ("q".to_string(), "Q".to_string()),
                Src::I => ("i".to_string(), "I".to_string()),
            };
            let first = if acc { "ACC".to_string() } else { vf(fd) };
            format!(
                "{name}{a}{suffix}.{} {first}, {}, {second}",
                dest(d),
                vf(fs)
            )
        }
        Upper::Opmula { fs, ft } => format!("OPMULA.xyz ACC, {}, {}", vf(fs), vf(ft)),
        Upper::Opmsub { fd, fs, ft } => format!("OPMSUB.xyz {}, {}, {}", vf(fd), vf(fs), vf(ft)),
        Upper::Abs { dest: d, ft, fs } => format!("ABS.{} {}, {}", dest(d), vf(ft), vf(fs)),
        Upper::Ftoi { n, dest: d, ft, fs } => format!("FTOI{n}.{} {}, {}", dest(d), vf(ft), vf(fs)),
        Upper::Itof { n, dest: d, ft, fs } => format!("ITOF{n}.{} {}, {}", dest(d), vf(ft), vf(fs)),
        Upper::Clip { fs, ft } => format!("CLIPw.xyz {}, {}w", vf(fs), vf(ft)),
        Upper::Invalid(w) => format!("<upper {w:08x}>"),
    };
    for (bit, tag) in [
        (I_BIT, "[I]"),
        (E_BIT, "[E]"),
        (M_BIT, "[M]"),
        (D_BIT, "[D]"),
        (T_BIT, "[T]"),
    ] {
        if op & bit != 0 {
            s.push(' ');
            s.push_str(tag);
        }
    }
    s
}

/// Disassembles a lower word (as an instruction; see [`disasm_pair`] for
/// I-bit pairs).
pub fn disasm_lower(op: u32) -> String {
    let fl = |o: FlOp| match o {
        FlOp::Eq => "EQ",
        FlOp::And => "AND",
        FlOp::Or => "OR",
    };
    match decode_lower(op) {
        Lower::Nop => "NOP".into(),
        Lower::Lq {
            dest: d,
            ft,
            is,
            imm,
        } => format!("LQ.{} {}, {imm}({})", dest(d), vf(ft), vi(is)),
        Lower::Sq {
            dest: d,
            fs,
            it,
            imm,
        } => format!("SQ.{} {}, {imm}({})", dest(d), vf(fs), vi(it)),
        Lower::Ilw {
            dest: d,
            it,
            is,
            imm,
        } => format!("ILW.{} {}, {imm}({})", dest(d), vi(it), vi(is)),
        Lower::Isw {
            dest: d,
            it,
            is,
            imm,
        } => format!("ISW.{} {}, {imm}({})", dest(d), vi(it), vi(is)),
        Lower::Iaddiu { it, is, imm } => format!("IADDIU {}, {}, 0x{imm:x}", vi(it), vi(is)),
        Lower::Isubiu { it, is, imm } => format!("ISUBIU {}, {}, 0x{imm:x}", vi(it), vi(is)),
        Lower::Fc { op: o, imm } => {
            let n = match o {
                FcOp::Eq => "FCEQ VI01,",
                FcOp::Set => "FCSET",
                FcOp::And => "FCAND VI01,",
                FcOp::Or => "FCOR VI01,",
            };
            format!("{n} 0x{imm:06x}")
        }
        Lower::Fcget { it } => format!("FCGET {}", vi(it)),
        Lower::Fs { op: o, it, imm } => format!("FS{} {}, 0x{imm:03x}", fl(o), vi(it)),
        Lower::Fsset { imm } => format!("FSSET 0x{imm:03x}"),
        Lower::Fm { op: o, it, is } => format!("FM{} {}, {}", fl(o), vi(it), vi(is)),
        Lower::Br { cond, it, is, imm } => match cond {
            Cond::Always => format!("B {imm:+}"),
            Cond::Eq => format!("IBEQ {}, {}, {imm:+}", vi(it), vi(is)),
            Cond::Ne => format!("IBNE {}, {}, {imm:+}", vi(it), vi(is)),
            Cond::Ltz => format!("IBLTZ {}, {imm:+}", vi(is)),
            Cond::Gtz => format!("IBGTZ {}, {imm:+}", vi(is)),
            Cond::Lez => format!("IBLEZ {}, {imm:+}", vi(is)),
            Cond::Gez => format!("IBGEZ {}, {imm:+}", vi(is)),
        },
        Lower::Bal { it, imm } => format!("BAL {}, {imm:+}", vi(it)),
        Lower::Jr { is } => format!("JR {}", vi(is)),
        Lower::Jalr { it, is } => format!("JALR {}, {}", vi(it), vi(is)),
        Lower::Ialu { op: o, id, is, it } => {
            let n = match o {
                IOp::Add => "IADD",
                IOp::Sub => "ISUB",
                IOp::And => "IAND",
                IOp::Or => "IOR",
            };
            format!("{n} {}, {}, {}", vi(id), vi(is), vi(it))
        }
        Lower::Iaddi { it, is, imm } => format!("IADDI {}, {}, {imm}", vi(it), vi(is)),
        Lower::Move { dest: d, ft, fs } => {
            if d == 0 {
                "NOP".into()
            } else {
                format!("MOVE.{} {}, {}", dest(d), vf(ft), vf(fs))
            }
        }
        Lower::Mr32 { dest: d, ft, fs } => format!("MR32.{} {}, {}", dest(d), vf(ft), vf(fs)),
        Lower::Lqi { dest: d, ft, is } => format!("LQI.{} {}, ({}++)", dest(d), vf(ft), vi(is)),
        Lower::Sqi { dest: d, fs, it } => format!("SQI.{} {}, ({}++)", dest(d), vf(fs), vi(it)),
        Lower::Lqd { dest: d, ft, is } => format!("LQD.{} {}, (--{})", dest(d), vf(ft), vi(is)),
        Lower::Sqd { dest: d, fs, it } => format!("SQD.{} {}, (--{})", dest(d), vf(fs), vi(it)),
        Lower::Div { fs, fsf, ft, ftf } => {
            format!(
                "DIV Q, {}{}, {}{}",
                vf(fs),
                F[fsf as usize],
                vf(ft),
                F[ftf as usize]
            )
        }
        Lower::Sqrt { ft, ftf } => format!("SQRT Q, {}{}", vf(ft), F[ftf as usize]),
        Lower::Rsqrt { fs, fsf, ft, ftf } => {
            format!(
                "RSQRT Q, {}{}, {}{}",
                vf(fs),
                F[fsf as usize],
                vf(ft),
                F[ftf as usize]
            )
        }
        Lower::Waitq => "WAITQ".into(),
        Lower::Mtir { it, fs, fsf } => format!("MTIR {}, {}{}", vi(it), vf(fs), F[fsf as usize]),
        Lower::Mfir { dest: d, ft, is } => format!("MFIR.{} {}, {}", dest(d), vf(ft), vi(is)),
        Lower::Ilwr { dest: d, it, is } => format!("ILWR.{} {}, ({})", dest(d), vi(it), vi(is)),
        Lower::Iswr { dest: d, it, is } => format!("ISWR.{} {}, ({})", dest(d), vi(it), vi(is)),
        Lower::Rnext { dest: d, ft } => format!("RNEXT.{} {}, R", dest(d), vf(ft)),
        Lower::Rget { dest: d, ft } => format!("RGET.{} {}, R", dest(d), vf(ft)),
        Lower::Rinit { fs, fsf } => format!("RINIT R, {}{}", vf(fs), F[fsf as usize]),
        Lower::Rxor { fs, fsf } => format!("RXOR R, {}{}", vf(fs), F[fsf as usize]),
        Lower::Mfp { dest: d, ft } => format!("MFP.{} {}, P", dest(d), vf(ft)),
        Lower::Xtop { it } => format!("XTOP {}", vi(it)),
        Lower::Xitop { it } => format!("XITOP {}", vi(it)),
        Lower::Xgkick { is } => format!("XGKICK {}", vi(is)),
        Lower::Efu { op: e, fs, fsf } => {
            let name = e.name().to_uppercase();
            if e.single() {
                format!("{name} P, {}{}", vf(fs), F[fsf as usize])
            } else {
                format!("{name} P, {}", vf(fs))
            }
        }
        Lower::Waitp => "WAITP".into(),
        Lower::Invalid(w) => format!("<lower {w:08x}>"),
    }
}

/// Disassembles a pair; with the I bit the lower word is shown as the
/// immediate loaded into I.
pub fn disasm_pair(upper: u32, lower: u32) -> String {
    let l = if upper & I_BIT != 0 {
        format!("LOI 0x{lower:08x}")
    } else {
        disasm_lower(lower)
    };
    format!("{:<40} {l}", disasm_upper(upper))
}
