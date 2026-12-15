//! Compact MIPS I disassembler for debugging output.

const REG: [&str; 32] = [
    "zero", "at", "v0", "v1", "a0", "a1", "a2", "a3", "t0", "t1", "t2", "t3", "t4", "t5", "t6",
    "t7", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "t8", "t9", "k0", "k1", "gp", "sp", "fp",
    "ra",
];

/// Disassemble one instruction word located at `pc` (branch and jump
/// targets are printed as absolute addresses).
pub fn disasm(op: u32, pc: u32) -> String {
    let rs = REG[((op >> 21) & 31) as usize];
    let rt = REG[((op >> 16) & 31) as usize];
    let rd = REG[((op >> 11) & 31) as usize];
    let rtn = (op >> 16) & 31;
    let rdn = (op >> 11) & 31;
    let sa = (op >> 6) & 31;
    let imm = op & 0xFFFF;
    let simm = imm as u16 as i16 as i32;
    let btarget = pc.wrapping_add(4).wrapping_add((simm << 2) as u32);
    let jtarget = (pc.wrapping_add(4) & 0xF000_0000) | ((op & 0x03FF_FFFF) << 2);
    let mem = |name: &str| format!("{name} {rt}, {simm}({rs})");
    match op >> 26 {
        0x00 => {
            let r3 = |n: &str| format!("{n} {rd}, {rs}, {rt}");
            match op & 0x3F {
                0x00 if op == 0 => "nop".into(),
                0x00 => format!("sll {rd}, {rt}, {sa}"),
                0x02 => format!("srl {rd}, {rt}, {sa}"),
                0x03 => format!("sra {rd}, {rt}, {sa}"),
                0x04 => format!("sllv {rd}, {rt}, {rs}"),
                0x06 => format!("srlv {rd}, {rt}, {rs}"),
                0x07 => format!("srav {rd}, {rt}, {rs}"),
                0x08 => format!("jr {rs}"),
                0x09 if rdn == 31 => format!("jalr {rs}"),
                0x09 => format!("jalr {rd}, {rs}"),
                0x0C => format!("syscall 0x{:x}", (op >> 6) & 0xF_FFFF),
                0x0D => format!("break 0x{:x}", (op >> 6) & 0xF_FFFF),
                0x10 => format!("mfhi {rd}"),
                0x11 => format!("mthi {rs}"),
                0x12 => format!("mflo {rd}"),
                0x13 => format!("mtlo {rs}"),
                0x18 => format!("mult {rs}, {rt}"),
                0x19 => format!("multu {rs}, {rt}"),
                0x1A => format!("div {rs}, {rt}"),
                0x1B => format!("divu {rs}, {rt}"),
                0x20 => r3("add"),
                0x21 => r3("addu"),
                0x22 => r3("sub"),
                0x23 => r3("subu"),
                0x24 => r3("and"),
                0x25 => r3("or"),
                0x26 => r3("xor"),
                0x27 => r3("nor"),
                0x2A => r3("slt"),
                0x2B => r3("sltu"),
                _ => format!(".word 0x{op:08x}"),
            }
        }
        0x01 => {
            let ge = rtn & 1 != 0;
            let link = rtn & 0x1E == 0x10;
            let n = match (ge, link) {
                (false, false) => "bltz",
                (true, false) => "bgez",
                (false, true) => "bltzal",
                (true, true) => "bgezal",
            };
            format!("{n} {rs}, 0x{btarget:08x}")
        }
        0x02 => format!("j 0x{jtarget:08x}"),
        0x03 => format!("jal 0x{jtarget:08x}"),
        0x04 => format!("beq {rs}, {rt}, 0x{btarget:08x}"),
        0x05 => format!("bne {rs}, {rt}, 0x{btarget:08x}"),
        0x06 => format!("blez {rs}, 0x{btarget:08x}"),
        0x07 => format!("bgtz {rs}, 0x{btarget:08x}"),
        0x08 => format!("addi {rt}, {rs}, {simm}"),
        0x09 => format!("addiu {rt}, {rs}, {simm}"),
        0x0A => format!("slti {rt}, {rs}, {simm}"),
        0x0B => format!("sltiu {rt}, {rs}, {simm}"),
        0x0C => format!("andi {rt}, {rs}, 0x{imm:x}"),
        0x0D => format!("ori {rt}, {rs}, 0x{imm:x}"),
        0x0E => format!("xori {rt}, {rs}, 0x{imm:x}"),
        0x0F => format!("lui {rt}, 0x{imm:x}"),
        0x10..=0x13 => {
            let z = (op >> 26) & 3;
            match (op >> 21) & 31 {
                0x00 => format!("mfc{z} {rt}, ${rdn}"),
                0x02 => format!("cfc{z} {rt}, ${rdn}"),
                0x04 => format!("mtc{z} {rt}, ${rdn}"),
                0x06 => format!("ctc{z} {rt}, ${rdn}"),
                n if n & 0x10 != 0 && z == 0 && op & 0x3F == 0x10 => "rfe".into(),
                n if n & 0x10 != 0 => format!("cop{z} 0x{:x}", op & 0x01FF_FFFF),
                _ => format!(".word 0x{op:08x}"),
            }
        }
        0x20 => mem("lb"),
        0x21 => mem("lh"),
        0x22 => mem("lwl"),
        0x23 => mem("lw"),
        0x24 => mem("lbu"),
        0x25 => mem("lhu"),
        0x26 => mem("lwr"),
        0x28 => mem("sb"),
        0x29 => mem("sh"),
        0x2A => mem("swl"),
        0x2B => mem("sw"),
        0x2E => mem("swr"),
        0x30..=0x33 => format!("lwc{} ${rtn}, {simm}({rs})", (op >> 26) & 3),
        0x38..=0x3B => format!("swc{} ${rtn}, {simm}({rs})", (op >> 26) & 3),
        _ => format!(".word 0x{op:08x}"),
    }
}
