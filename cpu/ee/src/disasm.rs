//! Disassembler (conventional MIPS register names, EE mnemonics).

use crate::decode::{Form, Op, decode};

const GPR: [&str; 32] = [
    "zero", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5", "t6",
    "t7", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp", "fp",
    "ra",
];

const COP0: [&str; 32] = [
    "Index", "Random", "EntryLo0", "EntryLo1", "Context", "PageMask", "Wired", "$7", "BadVAddr",
    "Count", "EntryHi", "Compare", "Status", "Cause", "EPC", "PRId", "Config", "$17", "$18", "$19",
    "$20", "$21", "$22", "BadPAddr", "Debug", "Perf", "$26", "$27", "TagLo", "TagHi", "ErrorEPC",
    "$31",
];

const DBG: [&str; 8] = ["bpc", "?", "iab", "iabm", "dab", "dabm", "dvb", "dvbm"];
const PMFHL: [&str; 5] = ["lw", "uw", "slw", "lh", "sh"];

fn g(r: u8) -> &'static str {
    GPR[r as usize]
}

/// Disassembles one instruction word located at `pc`.
pub fn disasm(op: u32, pc: u32) -> String {
    let i = decode(op);
    let name = i.op.name();
    let off = i.imm as i32;
    let btarget = pc.wrapping_add(4).wrapping_add(i.imm << 2);
    match i.op.form() {
        Form::RdRsRt => {
            if matches!(
                i.op,
                Op::Mult
                    | Op::Multu
                    | Op::Mult1
                    | Op::Multu1
                    | Op::Madd
                    | Op::Maddu
                    | Op::Madd1
                    | Op::Maddu1
            ) && i.rd == 0
            {
                format!("{name} {}, {}", g(i.rs), g(i.rt))
            } else {
                format!("{name} {}, {}, {}", g(i.rd), g(i.rs), g(i.rt))
            }
        }
        Form::RdRtRs => format!("{name} {}, {}, {}", g(i.rd), g(i.rt), g(i.rs)),
        Form::RdRtSa => {
            if op == 0 {
                "nop".into()
            } else {
                format!("{name} {}, {}, {}", g(i.rd), g(i.rt), i.sa)
            }
        }
        Form::RdRt => format!("{name} {}, {}", g(i.rd), g(i.rt)),
        Form::RdRs => format!("{name} {}, {}", g(i.rd), g(i.rs)),
        Form::RsRt => format!("{name} {}, {}", g(i.rs), g(i.rt)),
        Form::Rd => format!("{name} {}", g(i.rd)),
        Form::Rs => format!("{name} {}", g(i.rs)),
        Form::Jalr => {
            if i.rd == 31 {
                format!("{name} {}", g(i.rs))
            } else {
                format!("{name} {}, {}", g(i.rd), g(i.rs))
            }
        }
        Form::RtRsImm => {
            if matches!(i.op, Op::Andi | Op::Ori | Op::Xori) {
                format!("{name} {}, {}, 0x{:x}", g(i.rt), g(i.rs), i.imm & 0xFFFF)
            } else {
                format!("{name} {}, {}, {}", g(i.rt), g(i.rs), off)
            }
        }
        Form::RtImm => format!("{name} {}, 0x{:x}", g(i.rt), i.imm & 0xFFFF),
        Form::RsImm => {
            if matches!(i.op, Op::Mtsab | Op::Mtsah) {
                format!("{name} {}, 0x{:x}", g(i.rs), i.imm & 0xFFFF)
            } else {
                format!("{name} {}, {}", g(i.rs), off)
            }
        }
        Form::Br2 => format!("{name} {}, {}, 0x{btarget:08x}", g(i.rs), g(i.rt)),
        Form::Br1 => format!("{name} {}, 0x{btarget:08x}", g(i.rs)),
        Form::Br0 => format!("{name} 0x{btarget:08x}"),
        Form::Jump => format!(
            "{name} 0x{:08x}",
            (pc.wrapping_add(4) & 0xF000_0000) | (i.imm << 2)
        ),
        Form::Mem => format!("{name} {}, {}({})", g(i.rt), off, g(i.rs)),
        Form::MemF => format!("{name} $f{}, {}({})", i.rt, off, g(i.rs)),
        Form::MemV => format!("{name} vf{}, {}({})", i.rt, off, g(i.rs)),
        Form::Cache => format!("{name} 0x{:02x}, {}({})", i.rt, off, g(i.rs)),
        Form::Pref => format!("{name} {}, {}({})", i.rt, off, g(i.rs)),
        Form::Code => {
            if i.imm == 0 {
                name.into()
            } else {
                format!("{name} 0x{:x}", i.imm)
            }
        }
        Form::None => {
            if i.op == Op::Sync {
                if op & (1 << 10) != 0 {
                    "sync.p".into()
                } else {
                    "sync.l".into()
                }
            } else {
                name.into()
            }
        }
        Form::Cop0 => {
            let dir = if i.op == Op::Mfc0 { "mf" } else { "mt" };
            match i.rd {
                24 => format!("{dir}{} {}", DBG[(op & 7) as usize], g(i.rt)),
                25 if op & 1 == 0 => format!("{dir}ps {}, 0", g(i.rt)),
                25 => format!("{dir}pc {}, {}", g(i.rt), (op >> 1) & 1),
                _ => format!("{name} {}, {}", g(i.rt), COP0[i.rd as usize]),
            }
        }
        Form::MovF => format!("{name} {}, $f{}", g(i.rt), i.rd),
        Form::MovFc => format!("{name} {}, $fcr{}", g(i.rt), i.rd),
        Form::FdFsFt => format!("{name} $f{}, $f{}, $f{}", i.sa, i.rd, i.rt),
        Form::FdFs => format!("{name} $f{}, $f{}", i.sa, i.rd),
        Form::FsFt => format!("{name} $f{}, $f{}", i.rd, i.rt),
        Form::FdFt => format!("{name} $f{}, $f{}", i.sa, i.rt),
        Form::MovV => {
            let il = if op & 1 != 0 { ".i" } else { ".ni" };
            format!("{name}{il} {}, vf{}", g(i.rt), i.rd)
        }
        Form::MovVc => {
            let il = if op & 1 != 0 { ".i" } else { ".ni" };
            format!("{name}{il} {}, vi{}", g(i.rt), i.rd)
        }
        Form::Cop2 => format!("cop2 0x{:07x}", op & 0x01FF_FFFF),
        Form::Pmfhl => format!("{name}.{} {}", PMFHL[i.sa as usize], g(i.rd)),
        Form::Pmthl => format!("{name}.lw {}", g(i.rs)),
        Form::Invalid => format!(".word 0x{op:08x}"),
    }
}
