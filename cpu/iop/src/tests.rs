use super::*;

// ---- test bus ----------------------------------------------------------------

const RAM: usize = 0x10000;

struct Bus {
    ram: Vec<u8>,
    irq: bool,
    /// (physical address, value, size in bytes) of every write.
    writes: Vec<(u32, u32, u8)>,
    /// Physical addresses of every read (data and fetch).
    reads: Vec<u32>,
}

impl Bus {
    fn new() -> Self {
        Self {
            ram: vec![0; RAM],
            irq: false,
            writes: Vec::new(),
            reads: Vec::new(),
        }
    }
    fn w32(&mut self, a: u32, v: u32) {
        self.ram[a as usize..a as usize + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn r32(&self, a: u32) -> u32 {
        u32::from_le_bytes(self.ram[a as usize..a as usize + 4].try_into().unwrap())
    }
    fn data_writes(&self) -> usize {
        self.writes.len()
    }
}

impl IopBus for Bus {
    fn read8(&mut self, a: u32) -> u8 {
        self.reads.push(a);
        self.ram.get(a as usize).copied().unwrap_or(0)
    }
    fn read16(&mut self, a: u32) -> u16 {
        self.reads.push(a);
        if (a as usize) + 2 <= RAM {
            u16::from_le_bytes([self.ram[a as usize], self.ram[a as usize + 1]])
        } else {
            0
        }
    }
    fn read32(&mut self, a: u32) -> u32 {
        self.reads.push(a);
        if (a as usize) + 4 <= RAM {
            self.r32(a)
        } else {
            0
        }
    }
    fn write8(&mut self, a: u32, v: u8) {
        self.writes.push((a, v as u32, 1));
        if (a as usize) < RAM {
            self.ram[a as usize] = v;
        }
    }
    fn write16(&mut self, a: u32, v: u16) {
        self.writes.push((a, v as u32, 2));
        if (a as usize) + 2 <= RAM {
            self.ram[a as usize..a as usize + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    fn write32(&mut self, a: u32, v: u32) {
        self.writes.push((a, v, 4));
        if (a as usize) + 4 <= RAM {
            self.w32(a, v);
        }
    }
    fn irq_pending(&mut self) -> bool {
        self.irq
    }
}

// ---- encoders ----------------------------------------------------------------

fn r(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
}
fn i(op: u32, rs: u32, rt: u32, imm: u32) -> u32 {
    (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)
}
fn jx(op: u32, target: u32) -> u32 {
    (op << 26) | ((target >> 2) & 0x03FF_FFFF)
}
const NOP: u32 = 0;
fn addiu(rt: u32, rs: u32, imm: i32) -> u32 {
    i(0x09, rs, rt, imm as u32)
}
fn addu(rd: u32, rs: u32, rt: u32) -> u32 {
    r(0x21, rs, rt, rd, 0)
}
fn lw(rt: u32, off: i32, base: u32) -> u32 {
    i(0x23, base, rt, off as u32)
}
fn sw(rt: u32, off: i32, base: u32) -> u32 {
    i(0x2B, base, rt, off as u32)
}
fn mfc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (rt << 16) | (rd << 11)
}
fn mtc0(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
}
const RFE: u32 = (0x10 << 26) | (1 << 25) | 0x10;
const SYSCALL: u32 = 0x0C;
const BREAK: u32 = 0x0D;

const BASE: u32 = 0x1000;
const KBASE: u32 = 0x8000_0000 | BASE;

/// CPU in kernel mode with RAM vectors, running `prog` from 0x8000_1000.
fn setup(prog: &[u32]) -> (Iop, Bus) {
    let mut bus = Bus::new();
    for (n, &op) in prog.iter().enumerate() {
        bus.w32(BASE + 4 * n as u32, op);
    }
    let mut cpu = Iop::new();
    cpu.cop0[COP0_SR] = 0;
    cpu.jump_to(KBASE);
    (cpu, bus)
}

fn run(cpu: &mut Iop, bus: &mut Bus, n: usize) {
    for _ in 0..n {
        cpu.step(bus);
    }
}

fn exc_code(cpu: &Iop) -> u32 {
    (cpu.cop0[COP0_CAUSE] >> 2) & 0x1F
}

// ---- reset / mapping ---------------------------------------------------------

#[test]
fn reset_state() {
    let cpu = Iop::new();
    assert_eq!(cpu.pc, 0xBFC0_0000);
    assert_eq!(cpu.next_pc, 0xBFC0_0004);
    assert_eq!(cpu.cop0[COP0_SR] & SR_BEV, SR_BEV);
    assert_eq!(cpu.cop0[COP0_SR] & (SR_IEC | SR_KUC), 0);
    assert_eq!(cpu.cop0[COP0_PRID], PRID_VALUE);
}

#[test]
fn segments_map_to_physical_addresses() {
    assert_eq!(phys(0x0000_1234), 0x1234);
    assert_eq!(phys(0x8000_1234), 0x1234);
    assert_eq!(phys(0xA000_1234), 0x1234);
    assert_eq!(phys(0xBFC0_0000), 0x1FC0_0000);
    assert_eq!(phys(0xFFFE_0130), 0xFFFE_0130);
    // Fetches from KSEG1 reach the bus physically.
    let mut bus = Bus::new();
    bus.w32(0x2000, addiu(1, 0, 7));
    let mut cpu = Iop::new();
    cpu.jump_to(0xA000_2000);
    cpu.step(&mut bus);
    assert_eq!(bus.reads[0], 0x2000);
    assert_eq!(cpu.gpr[1], 7);
}

#[test]
fn cache_control_window_passes_through_unmasked() {
    let (mut cpu, mut bus) = setup(&[sw(2, 0x130, 1)]);
    cpu.gpr[1] = 0xFFFE_0000;
    cpu.gpr[2] = 0x1234;
    cpu.step(&mut bus);
    assert_eq!(bus.writes, vec![(0xFFFE_0130, 0x1234, 4)]);
}

// ---- ALU -----------------------------------------------------------------------

#[test]
fn alu_register_ops() {
    let (mut cpu, mut bus) = setup(&[
        addu(3, 1, 2),
        r(0x23, 1, 2, 4, 0),  // subu
        r(0x24, 1, 2, 5, 0),  // and
        r(0x25, 1, 2, 6, 0),  // or
        r(0x26, 1, 2, 7, 0),  // xor
        r(0x27, 1, 2, 8, 0),  // nor
        r(0x2A, 1, 2, 9, 0),  // slt  (signed: -16 < 0x0F0F)
        r(0x2B, 1, 2, 10, 0), // sltu (unsigned: big > small)
        r(0x20, 2, 2, 11, 0), // add without overflow
        r(0x22, 2, 1, 12, 0), // sub without overflow
    ]);
    cpu.gpr[1] = 0xFFFF_FFF0;
    cpu.gpr[2] = 0x0000_0F0F;
    run(&mut cpu, &mut bus, 10);
    assert_eq!(cpu.gpr[3], 0x0000_0EFF);
    assert_eq!(cpu.gpr[4], 0xFFFF_F0E1);
    assert_eq!(cpu.gpr[5], 0x0000_0F00);
    assert_eq!(cpu.gpr[6], 0xFFFF_FFFF);
    assert_eq!(cpu.gpr[7], 0xFFFF_F0FF);
    assert_eq!(cpu.gpr[8], 0);
    assert_eq!(cpu.gpr[9], 1);
    assert_eq!(cpu.gpr[10], 0);
    assert_eq!(cpu.gpr[11], 0x1E1E);
    assert_eq!(cpu.gpr[12], 0x0F1F);
}

#[test]
fn alu_immediate_ops() {
    let (mut cpu, mut bus) = setup(&[
        addiu(2, 1, -1),
        i(0x08, 1, 3, 0x8000),  // addi -32768
        i(0x0A, 1, 4, 0xFFFF),  // slti 5 < -1 ? 0
        i(0x0B, 1, 5, 0xFFFF),  // sltiu 5 < 0xFFFFFFFF ? 1
        i(0x0C, 6, 7, 0xFFFF),  // andi zero-extends
        i(0x0D, 0, 8, 0x8001),  // ori zero-extends
        i(0x0E, 6, 9, 0x00FF),  // xori
        i(0x0F, 0, 10, 0x8123), // lui
        i(0x0A, 6, 11, 0x0001), // slti -1 < 1 -> 1
    ]);
    cpu.gpr[1] = 5;
    cpu.gpr[6] = 0xFFFF_FFFF;
    run(&mut cpu, &mut bus, 9);
    assert_eq!(cpu.gpr[2], 4);
    assert_eq!(cpu.gpr[3], 5u32.wrapping_sub(32768));
    assert_eq!(cpu.gpr[4], 0);
    assert_eq!(cpu.gpr[5], 1);
    assert_eq!(cpu.gpr[7], 0x0000_FFFF);
    assert_eq!(cpu.gpr[8], 0x0000_8001);
    assert_eq!(cpu.gpr[9], 0xFFFF_FF00);
    assert_eq!(cpu.gpr[10], 0x8123_0000);
    assert_eq!(cpu.gpr[11], 1);
}

#[test]
fn shifts() {
    let (mut cpu, mut bus) = setup(&[
        r(0x00, 0, 1, 2, 4), // sll
        r(0x02, 0, 1, 3, 4), // srl
        r(0x03, 0, 1, 4, 4), // sra
        r(0x04, 5, 1, 6, 0), // sllv (amount 33 -> 1)
        r(0x06, 5, 1, 7, 0), // srlv
        r(0x07, 5, 1, 8, 0), // srav
    ]);
    cpu.gpr[1] = 0x8000_00F1;
    cpu.gpr[5] = 33;
    run(&mut cpu, &mut bus, 6);
    assert_eq!(cpu.gpr[2], 0x0000_0F10);
    assert_eq!(cpu.gpr[3], 0x0800_000F);
    assert_eq!(cpu.gpr[4], 0xF800_000F);
    assert_eq!(cpu.gpr[6], 0x0000_01E2);
    assert_eq!(cpu.gpr[7], 0x4000_0078);
    assert_eq!(cpu.gpr[8], 0xC000_0078);
}

#[test]
fn register_zero_stays_zero() {
    let (mut cpu, mut bus) = setup(&[addiu(0, 0, 5), lw(0, 0, 0), NOP, addu(1, 0, 0)]);
    bus.w32(0, 0xDEAD_BEEF);
    run(&mut cpu, &mut bus, 4);
    assert_eq!(cpu.gpr[0], 0);
    assert_eq!(cpu.gpr[1], 0);
}

// ---- overflow ----------------------------------------------------------------

#[test]
fn add_overflow_traps_and_leaves_rd() {
    let (mut cpu, mut bus) = setup(&[r(0x20, 1, 2, 3, 0)]);
    cpu.gpr[1] = 0x7FFF_FFFF;
    cpu.gpr[2] = 1;
    cpu.gpr[3] = 0xAAAA;
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr[3], 0xAAAA);
    assert_eq!(exc_code(&cpu), EXC_OV);
    assert_eq!(cpu.cop0[COP0_EPC], KBASE);
    assert_eq!(cpu.pc, GENERAL_VECTOR);
}

#[test]
fn addi_overflow_traps_addiu_does_not() {
    let (mut cpu, mut bus) = setup(&[addiu(3, 1, 1), i(0x08, 1, 4, 1)]);
    cpu.gpr[1] = 0x7FFF_FFFF;
    cpu.gpr[4] = 0x55;
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.gpr[3], 0x8000_0000);
    assert_eq!(cpu.gpr[4], 0x55);
    assert_eq!(exc_code(&cpu), EXC_OV);
    assert_eq!(cpu.cop0[COP0_EPC], KBASE + 4);
}

#[test]
fn sub_overflow_traps_subu_does_not() {
    let (mut cpu, mut bus) = setup(&[r(0x23, 1, 2, 3, 0), r(0x22, 1, 2, 4, 0)]);
    cpu.gpr[1] = 0x8000_0000;
    cpu.gpr[2] = 1;
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.gpr[3], 0x7FFF_FFFF);
    assert_eq!(cpu.gpr[4], 0);
    assert_eq!(exc_code(&cpu), EXC_OV);
}

// ---- load delay ------------------------------------------------------------------

#[test]
fn load_result_is_not_visible_in_the_delay_slot() {
    let (mut cpu, mut bus) = setup(&[lw(1, 0x100, 0), addu(2, 1, 0), addu(3, 1, 0)]);
    bus.w32(0x100, 0x1234_5678);
    cpu.gpr[1] = 0x11;
    run(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.gpr[2], 0x11);
    assert_eq!(cpu.gpr[3], 0x1234_5678);
    assert_eq!(cpu.gpr[1], 0x1234_5678);
}

#[test]
fn second_load_to_same_register_in_slot_wins() {
    let (mut cpu, mut bus) = setup(&[
        lw(1, 0x100, 0),
        lw(1, 0x104, 0),
        addu(2, 1, 0),
        addu(3, 1, 0),
    ]);
    bus.w32(0x100, 0xAAAA);
    bus.w32(0x104, 0xBBBB);
    cpu.gpr[1] = 0x11;
    run(&mut cpu, &mut bus, 4);
    assert_eq!(
        cpu.gpr[2], 0x11,
        "first load discarded, second still in flight"
    );
    assert_eq!(cpu.gpr[3], 0xBBBB);
}

#[test]
fn loads_to_different_registers_both_land() {
    let (mut cpu, mut bus) = setup(&[
        lw(1, 0x100, 0),
        lw(2, 0x104, 0),
        addu(3, 1, 0),
        addu(4, 2, 0),
    ]);
    bus.w32(0x100, 0xAAAA);
    bus.w32(0x104, 0xBBBB);
    run(&mut cpu, &mut bus, 4);
    assert_eq!(cpu.gpr[3], 0xAAAA);
    assert_eq!(cpu.gpr[4], 0xBBBB);
}

#[test]
fn alu_write_in_load_slot_wins() {
    let (mut cpu, mut bus) = setup(&[lw(1, 0x100, 0), addiu(1, 0, 5), addu(2, 1, 0)]);
    bus.w32(0x100, 0xAAAA);
    run(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.gpr[1], 5);
    assert_eq!(cpu.gpr[2], 5);
}

#[test]
fn load_address_uses_old_base_in_slot() {
    // lw r1,(r0); lw r2,0x100(r1): the second load uses r1's old value.
    let (mut cpu, mut bus) = setup(&[lw(1, 0x200, 0), lw(2, 0x100, 1), NOP]);
    bus.w32(0x200, 0x40);
    bus.w32(0x100, 0x1111);
    bus.w32(0x140, 0x2222);
    run(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.gpr[2], 0x1111);
}

#[test]
fn pending_load_lands_when_next_instruction_faults() {
    let (mut cpu, mut bus) = setup(&[lw(1, 0x100, 0), SYSCALL]);
    bus.w32(0x100, 0x77);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.gpr[1], 0x77);
    assert_eq!(cpu.load_reg, 0);
}

#[test]
fn byte_and_half_loads_extend() {
    let (mut cpu, mut bus) = setup(&[
        i(0x20, 0, 1, 0x100), // lb
        i(0x24, 0, 2, 0x100), // lbu
        i(0x21, 0, 3, 0x102), // lh
        i(0x25, 0, 4, 0x102), // lhu
        i(0x20, 0, 5, 0x101), // lb positive
        NOP,
    ]);
    bus.w32(0x100, 0x8001_7F80);
    run(&mut cpu, &mut bus, 6);
    assert_eq!(cpu.gpr[1], 0xFFFF_FF80);
    assert_eq!(cpu.gpr[2], 0x80);
    assert_eq!(cpu.gpr[3], 0xFFFF_8001);
    assert_eq!(cpu.gpr[4], 0x8001);
    assert_eq!(cpu.gpr[5], 0x7F);
}

#[test]
fn stores_write_their_width() {
    let (mut cpu, mut bus) = setup(&[i(0x28, 0, 1, 0x103), i(0x29, 0, 1, 0x106), sw(1, 0x108, 0)]);
    cpu.gpr[1] = 0x1122_3344;
    run(&mut cpu, &mut bus, 3);
    assert_eq!(
        bus.writes,
        vec![
            (0x103, 0x44, 1),
            (0x106, 0x3344, 2),
            (0x108, 0x1122_3344, 4)
        ]
    );
    assert_eq!(bus.r32(0x100), 0x4400_0000);
    assert_eq!(bus.r32(0x104), 0x3344_0000);
}

// ---- unaligned word access -------------------------------------------------------

#[test]
fn lwl_merges_by_offset() {
    let want = [0x44AA_BBCC, 0x3344_BBCC, 0x2233_44CC, 0x1122_3344];
    for k in 0..4 {
        let (mut cpu, mut bus) = setup(&[i(0x22, 0, 1, 0x100 + k), NOP]);
        bus.w32(0x100, 0x1122_3344);
        cpu.gpr[1] = 0xDDAA_BBCC;
        run(&mut cpu, &mut bus, 2);
        assert_eq!(cpu.gpr[1], want[k as usize], "lwl offset {k}");
    }
}

#[test]
fn lwr_merges_by_offset() {
    let want = [0x1122_3344, 0xDD11_2233, 0xDDAA_1122, 0xDDAA_BB11];
    for k in 0..4 {
        let (mut cpu, mut bus) = setup(&[i(0x26, 0, 1, 0x100 + k), NOP]);
        bus.w32(0x100, 0x1122_3344);
        cpu.gpr[1] = 0xDDAA_BBCC;
        run(&mut cpu, &mut bus, 2);
        assert_eq!(cpu.gpr[1], want[k as usize], "lwr offset {k}");
    }
}

#[test]
fn lwr_lwl_pair_loads_an_unaligned_word_back_to_back() {
    // Little-endian unaligned load of the word at 0x101: lwr 0x101 then
    // lwl 0x104, no instruction between (the in-flight value merges).
    let (mut cpu, mut bus) = setup(&[i(0x26, 0, 1, 0x101), i(0x22, 0, 1, 0x104), NOP]);
    bus.w32(0x100, 0x4433_2211);
    bus.w32(0x104, 0x8877_6655);
    cpu.gpr[1] = 0xFFFF_FFFF;
    run(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.gpr[1], 0x5544_3322);
}

#[test]
fn swl_merges_by_offset() {
    let want = [0xAABB_CC11, 0xAABB_1122, 0xAA11_2233, 0x1122_3344];
    for k in 0..4 {
        let (mut cpu, mut bus) = setup(&[i(0x2A, 0, 1, 0x100 + k)]);
        bus.w32(0x100, 0xAABB_CCDD);
        cpu.gpr[1] = 0x1122_3344;
        cpu.step(&mut bus);
        assert_eq!(bus.r32(0x100), want[k as usize], "swl offset {k}");
        assert_eq!(bus.data_writes() as u32, if k == 3 { 1 } else { k + 1 });
    }
}

#[test]
fn swr_merges_by_offset() {
    let want = [0x1122_3344, 0x2233_44DD, 0x3344_CCDD, 0x44BB_CCDD];
    for k in 0..4 {
        let (mut cpu, mut bus) = setup(&[i(0x2E, 0, 1, 0x100 + k)]);
        bus.w32(0x100, 0xAABB_CCDD);
        cpu.gpr[1] = 0x1122_3344;
        cpu.step(&mut bus);
        assert_eq!(bus.r32(0x100), want[k as usize], "swr offset {k}");
    }
}

// ---- address errors ------------------------------------------------------------------

#[test]
fn misaligned_loads_raise_adel() {
    for (op, off) in [(0x23, 0x102), (0x21, 0x101), (0x25, 0x103), (0x23, 0x101)] {
        let (mut cpu, mut bus) = setup(&[i(op, 0, 1, off), NOP]);
        cpu.gpr[1] = 0x99;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(exc_code(&cpu), EXC_ADEL);
        assert_eq!(cpu.cop0[COP0_BADVADDR], off);
        assert_eq!(cpu.cop0[COP0_EPC], KBASE);
        assert_eq!(cpu.gpr[1], 0x99);
        assert_eq!(cpu.load_reg, 0);
    }
}

#[test]
fn misaligned_stores_raise_ades_and_write_nothing() {
    for (op, off) in [(0x2B, 0x102), (0x29, 0x101)] {
        let (mut cpu, mut bus) = setup(&[i(op, 0, 1, off)]);
        cpu.step(&mut bus);
        assert_eq!(exc_code(&cpu), EXC_ADES);
        assert_eq!(cpu.cop0[COP0_BADVADDR], off);
        assert!(bus.writes.is_empty());
    }
}

#[test]
fn jump_to_misaligned_address_faults_on_fetch() {
    let (mut cpu, mut bus) = setup(&[r(0x08, 1, 0, 0, 0), addiu(2, 0, 1)]);
    cpu.gpr[1] = 0x8000_2002;
    run(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.gpr[2], 1, "delay slot ran");
    assert_eq!(exc_code(&cpu), EXC_ADEL);
    assert_eq!(cpu.cop0[COP0_BADVADDR], 0x8000_2002);
    assert_eq!(cpu.cop0[COP0_EPC], 0x8000_2002);
    assert_eq!(cpu.cop0[COP0_CAUSE] & CAUSE_BD, 0);
    assert_eq!(cpu.pc, GENERAL_VECTOR);
}

#[test]
fn user_mode_kernel_addresses_fault() {
    // Data: lw from KSEG0 in user mode.
    let mut bus = Bus::new();
    bus.w32(BASE, lw(1, 0, 2));
    let mut cpu = Iop::new();
    cpu.cop0[COP0_SR] = SR_KUC;
    cpu.jump_to(BASE);
    cpu.gpr[2] = 0x8000_0100;
    cpu.step(&mut bus);
    assert_eq!(exc_code(&cpu), EXC_ADEL);
    assert_eq!(cpu.cop0[COP0_BADVADDR], 0x8000_0100);
    assert_eq!(
        cpu.cop0[COP0_SR] & 0x3F,
        SR_KUC << 2,
        "kernel mode after entry"
    );
    assert_eq!(cpu.pc, GENERAL_VECTOR);
    // Fetch: jumping into KSEG0 in user mode.
    let mut cpu = Iop::new();
    cpu.cop0[COP0_SR] = SR_KUC;
    cpu.jump_to(KBASE);
    cpu.step(&mut bus);
    assert_eq!(exc_code(&cpu), EXC_ADEL);
    assert_eq!(cpu.cop0[COP0_EPC], KBASE);
}

// ---- branches and jumps -------------------------------------------------------------

#[test]
fn taken_branch_runs_delay_slot_then_target() {
    // 0: beq r0,r0,+3 ; 4: addiu r1,1 ; 8: addiu r2,1 ; C: addiu r3,1 ; 10: addiu r4,1
    let (mut cpu, mut bus) = setup(&[
        i(0x04, 0, 0, 3),
        addiu(1, 0, 1),
        addiu(2, 0, 1),
        addiu(3, 0, 1),
        addiu(4, 0, 1),
    ]);
    cpu.step(&mut bus);
    assert!(cpu.in_delay);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(
        (cpu.gpr[1], cpu.gpr[2], cpu.gpr[3], cpu.gpr[4]),
        (1, 0, 0, 1)
    );
    assert_eq!(cpu.pc, KBASE + 0x14);
}

#[test]
fn untaken_branch_still_runs_delay_slot() {
    let (mut cpu, mut bus) = setup(&[i(0x05, 0, 0, 3), addiu(1, 0, 1), addiu(2, 0, 1)]);
    run(&mut cpu, &mut bus, 3);
    assert_eq!((cpu.gpr[1], cpu.gpr[2]), (1, 1));
}

#[test]
fn conditional_branch_conditions() {
    // (opcode, rt field, value of rs, taken?)
    let cases = [
        (0x06, 0, 0u32, true),         // blez 0
        (0x06, 0, 1, false),           // blez 1
        (0x06, 0, 0x8000_0000, true),  // blez negative
        (0x07, 0, 1, true),            // bgtz 1
        (0x07, 0, 0, false),           // bgtz 0
        (0x01, 0, 0xFFFF_FFFF, true),  // bltz -1
        (0x01, 0, 0, false),           // bltz 0
        (0x01, 1, 0, true),            // bgez 0
        (0x01, 1, 0x8000_0000, false), // bgez negative
        (0x04, 2, 7, true),            // beq r1(7), r2(7)
        (0x05, 2, 7, false),           // bne r1(7), r2(7)
    ];
    for (op, rt, v, taken) in cases {
        let (mut cpu, mut bus) = setup(&[i(op, 1, rt, 4), NOP]);
        cpu.gpr[1] = v;
        cpu.gpr[2] = 7;
        run(&mut cpu, &mut bus, 2);
        let want = if taken { KBASE + 4 + 16 } else { KBASE + 8 };
        assert_eq!(cpu.pc, want, "op {op:#x} rt {rt} v {v:#x}");
    }
}

#[test]
fn backward_branch_offset() {
    let (mut cpu, mut bus) = setup(&[NOP, NOP, i(0x04, 0, 0, 0xFFFD), NOP]);
    run(&mut cpu, &mut bus, 4);
    assert_eq!(cpu.pc, KBASE);
}

#[test]
fn link_branches_write_ra_even_when_not_taken() {
    let (mut cpu, mut bus) = setup(&[i(0x01, 1, 0x10, 4), NOP]); // bltzal r1 (r1 = 1)
    cpu.gpr[1] = 1;
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.gpr[31], KBASE + 8);
    assert_eq!(cpu.pc, KBASE + 8);
    let (mut cpu, mut bus) = setup(&[i(0x01, 1, 0x11, 4), NOP]); // bgezal r1 taken
    cpu.gpr[1] = 1;
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.gpr[31], KBASE + 8);
    assert_eq!(cpu.pc, KBASE + 20);
}

#[test]
fn j_and_jal_use_the_delay_slot_region() {
    let (mut cpu, mut bus) = setup(&[jx(0x03, 0x2000), addiu(1, 0, 3)]);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.gpr[31], KBASE + 8);
    assert_eq!(cpu.gpr[1], 3);
    assert_eq!(cpu.pc, 0x8000_2000);
    let (mut cpu, mut bus) = setup(&[jx(0x02, 0x0ABC_DEF0), NOP]);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.pc, 0x8ABC_DEF0);
}

#[test]
fn jr_and_jalr() {
    let (mut cpu, mut bus) = setup(&[r(0x09, 1, 0, 5, 0), NOP]);
    cpu.gpr[1] = 0x8000_3000;
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.gpr[5], KBASE + 8);
    assert_eq!(cpu.pc, 0x8000_3000);
    // jalr r1,r1 jumps to the OLD r1.
    let (mut cpu, mut bus) = setup(&[r(0x09, 1, 0, 1, 0), NOP]);
    cpu.gpr[1] = 0x8000_3000;
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.pc, 0x8000_3000);
    assert_eq!(cpu.gpr[1], KBASE + 8);
    let (mut cpu, mut bus) = setup(&[r(0x08, 31, 0, 0, 0), NOP]);
    cpu.gpr[31] = 0x8000_0400;
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.pc, 0x8000_0400);
}

// ---- multiply / divide ----------------------------------------------------------------

fn muldiv(funct: u32, a: u32, b: u32) -> (u32, u32) {
    let (mut cpu, mut bus) = setup(&[r(funct, 1, 2, 0, 0)]);
    cpu.gpr[1] = a;
    cpu.gpr[2] = b;
    cpu.step(&mut bus);
    (cpu.hi, cpu.lo)
}

#[test]
fn mult_and_multu() {
    assert_eq!(muldiv(0x18, 0xFFFF_FFFF, 0xFFFF_FFFF), (0, 1));
    assert_eq!(muldiv(0x19, 0xFFFF_FFFF, 0xFFFF_FFFF), (0xFFFF_FFFE, 1));
    assert_eq!(muldiv(0x18, 0x8000_0000, 2), (0xFFFF_FFFF, 0));
    assert_eq!(muldiv(0x18, 0x1234_5678, 0x10), (1, 0x2345_6780));
}

#[test]
fn div_and_divu() {
    assert_eq!(
        muldiv(0x1A, (-7i32) as u32, 2),
        ((-1i32) as u32, (-3i32) as u32)
    );
    assert_eq!(muldiv(0x1A, 7, (-2i32) as u32), (1, (-3i32) as u32));
    assert_eq!(muldiv(0x1B, 0xFFFF_FFFF, 2), (1, 0x7FFF_FFFF));
}

#[test]
fn divide_by_zero_results() {
    assert_eq!(muldiv(0x1A, 5, 0), (5, 0xFFFF_FFFF));
    assert_eq!(muldiv(0x1A, 0, 0), (0, 0xFFFF_FFFF));
    assert_eq!(muldiv(0x1A, (-5i32) as u32, 0), ((-5i32) as u32, 1));
    assert_eq!(muldiv(0x1B, 0x8000_0005, 0), (0x8000_0005, 0xFFFF_FFFF));
}

#[test]
fn most_negative_divided_by_minus_one() {
    assert_eq!(muldiv(0x1A, 0x8000_0000, 0xFFFF_FFFF), (0, 0x8000_0000));
}

#[test]
fn hi_lo_moves_and_stall() {
    let (mut cpu, mut bus) = setup(&[
        r(0x11, 1, 0, 0, 0), // mthi r1
        r(0x13, 2, 0, 0, 0), // mtlo r2
        r(0x10, 0, 0, 3, 0), // mfhi r3
        r(0x12, 0, 0, 4, 0), // mflo r4
        r(0x18, 1, 2, 0, 0), // mult
        r(0x12, 0, 0, 5, 0), // mflo: stalls
        r(0x1A, 1, 2, 0, 0), // div
        NOP,
        r(0x10, 0, 0, 6, 0), // mfhi: stalls less one cycle
    ]);
    cpu.gpr[1] = 7;
    cpu.gpr[2] = 3;
    let costs: Vec<u32> = (0..9).map(|_| cpu.step(&mut bus)).collect();
    assert_eq!(cpu.gpr[3], 7);
    assert_eq!(cpu.gpr[4], 3);
    assert_eq!(cpu.gpr[5], 21);
    assert_eq!(cpu.gpr[6], 1);
    assert_eq!(&costs[..5], &[1, 1, 1, 1, 1]);
    assert_eq!(costs[5], 1 + (MULT_CYCLES as u32 - 1));
    assert_eq!(costs[8], 1 + (DIV_CYCLES as u32 - 2));
    assert_eq!(cpu.cycles, costs.iter().map(|&c| c as u64).sum::<u64>());
}

// ---- exceptions ------------------------------------------------------------------------

#[test]
fn syscall_and_break_codes_and_ku_ie_stack() {
    for (op, code) in [(SYSCALL, EXC_SYS), (BREAK, EXC_BP)] {
        let (mut cpu, mut bus) = setup(&[op]);
        cpu.cop0[COP0_SR] = 0x0000_FF00 | 0b01_10_01 | SR_CU0;
        cpu.step(&mut bus);
        assert_eq!(exc_code(&cpu), code);
        assert_eq!(cpu.cop0[COP0_EPC], KBASE);
        assert_eq!(cpu.cop0[COP0_SR] & 0x3F, 0b10_01_00);
        assert_eq!(cpu.cop0[COP0_SR] & !0x3F, 0x0000_FF00 | SR_CU0);
        assert_eq!(cpu.cop0[COP0_CAUSE] & CAUSE_BD, 0);
        assert_eq!(cpu.pc, GENERAL_VECTOR);
        assert!(!cpu.in_delay);
    }
}

#[test]
fn bev_selects_the_rom_vector() {
    let (mut cpu, mut bus) = setup(&[SYSCALL]);
    cpu.cop0[COP0_SR] = SR_BEV;
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, GENERAL_VECTOR_BEV);
    assert_eq!(cpu.next_pc, GENERAL_VECTOR_BEV + 4);
}

#[test]
fn exception_in_delay_slot_sets_bd_and_points_at_branch() {
    let (mut cpu, mut bus) = setup(&[NOP, i(0x04, 0, 0, 8), SYSCALL]);
    run(&mut cpu, &mut bus, 3);
    assert_eq!(exc_code(&cpu), EXC_SYS);
    assert_ne!(cpu.cop0[COP0_CAUSE] & CAUSE_BD, 0);
    assert_eq!(cpu.cop0[COP0_EPC], KBASE + 4);
    assert_eq!(cpu.pc, GENERAL_VECTOR);
}

#[test]
fn rfe_pops_the_stack_and_keeps_old_bits() {
    let (mut cpu, mut bus) = setup(&[RFE]);
    cpu.cop0[COP0_SR] = 0xFF00 | 0b11_10_01;
    cpu.step(&mut bus);
    assert_eq!(cpu.cop0[COP0_SR], 0xFF00 | 0b11_11_10);
}

#[test]
fn exception_then_rfe_restores_mode() {
    let (mut cpu, mut bus) = setup(&[SYSCALL]);
    bus.w32(0x80, RFE);
    cpu.cop0[COP0_SR] = 0b00_00_01;
    cpu.step(&mut bus);
    assert_eq!(cpu.cop0[COP0_SR] & 0x3F, 0b00_01_00);
    cpu.step(&mut bus);
    assert_eq!(cpu.cop0[COP0_SR] & 0x3F, 0b00_00_01);
}

#[test]
fn reserved_instruction() {
    for op in [
        0x3F << 26,
        0x01,
        0x2F << 26,
        (0x10 << 26) | (1 << 25) | 0x01,
    ] {
        let (mut cpu, mut bus) = setup(&[op]);
        cpu.step(&mut bus);
        assert_eq!(exc_code(&cpu), EXC_RI, "op {op:#x}");
    }
}

#[test]
fn coprocessor_unusable_reports_ce() {
    // (instruction, coprocessor)
    for (op, z) in [
        (0x11 << 26, 1),
        (0x13 << 26, 3),
        (0x12 << 26, 2),
        (0x32 << 26, 2), // lwc2
        (0x3A << 26, 2), // swc2
        (0x31 << 26, 1), // lwc1
    ] {
        let (mut cpu, mut bus) = setup(&[op]);
        cpu.step(&mut bus);
        assert_eq!(exc_code(&cpu), EXC_CPU, "op {op:#x}");
        assert_eq!((cpu.cop0[COP0_CAUSE] >> 28) & 3, z);
    }
}

#[test]
fn cop0_needs_cu0_in_user_mode() {
    let mut bus = Bus::new();
    bus.w32(BASE, mfc0(1, 12));
    bus.w32(BASE + 4, NOP);
    let mut cpu = Iop::new();
    cpu.cop0[COP0_SR] = SR_KUC;
    cpu.jump_to(BASE);
    cpu.step(&mut bus);
    assert_eq!(exc_code(&cpu), EXC_CPU);
    assert_eq!((cpu.cop0[COP0_CAUSE] >> 28) & 3, 0);
    let mut cpu = Iop::new();
    cpu.cop0[COP0_SR] = SR_KUC | SR_CU0;
    cpu.jump_to(BASE);
    run(&mut cpu, &mut bus, 2);
    assert_eq!(cpu.gpr[1], SR_KUC | SR_CU0);
}

// ---- COP0 -----------------------------------------------------------------------------------

#[test]
fn mfc0_has_a_load_delay() {
    let (mut cpu, mut bus) = setup(&[mfc0(1, 15), addu(2, 1, 0), addu(3, 1, 0)]);
    cpu.gpr[1] = 0x55;
    run(&mut cpu, &mut bus, 3);
    assert_eq!(cpu.gpr[2], 0x55);
    assert_eq!(cpu.gpr[3], PRID_VALUE);
}

#[test]
fn mtc0_register_rules() {
    let (mut cpu, mut bus) = setup(&[
        mtc0(1, 15), // PRId read-only
        mtc0(1, 13), // Cause: only IP0/IP1
        mtc0(1, 7),  // DCIC storage
        mtc0(1, 3),  // BPC storage
        mtc0(1, 14), // EPC storage
    ]);
    cpu.gpr[1] = 0xFFFF_FFFF;
    run(&mut cpu, &mut bus, 5);
    assert_eq!(cpu.cop0[COP0_PRID], PRID_VALUE);
    assert_eq!(cpu.cop0[COP0_CAUSE], CAUSE_SW);
    assert_eq!(cpu.cop0[COP0_DCIC], 0xFFFF_FFFF);
    assert_eq!(cpu.cop0[COP0_BPC], 0xFFFF_FFFF);
    assert_eq!(cpu.cop0[COP0_EPC], 0xFFFF_FFFF);
}

#[test]
fn isolated_cache_keeps_stores_off_the_bus() {
    let (mut cpu, mut bus) = setup(&[
        sw(1, 0x100, 0),
        i(0x29, 0, 1, 0x104),
        i(0x28, 0, 1, 0x106),
        i(0x2A, 0, 1, 0x109),
        i(0x2E, 0, 1, 0x10D),
    ]);
    cpu.cop0[COP0_SR] = SR_ISC;
    cpu.gpr[1] = 0x1234_5678;
    run(&mut cpu, &mut bus, 5);
    assert!(bus.writes.is_empty());
    assert_eq!(bus.r32(0x100), 0);
    // Clearing IsC lets stores through again.
    let (mut cpu, mut bus) = setup(&[sw(1, 0x100, 0)]);
    cpu.gpr[1] = 1;
    cpu.step(&mut bus);
    assert_eq!(bus.r32(0x100), 1);
}

// ---- interrupts -----------------------------------------------------------------------------

#[test]
fn interrupt_taken_before_instruction() {
    let (mut cpu, mut bus) = setup(&[addiu(1, 0, 1)]);
    cpu.cop0[COP0_SR] = SR_IEC | (1 << 10);
    bus.irq = true;
    let c = cpu.step(&mut bus);
    assert_eq!(c, INTERRUPT_CYCLES);
    assert_eq!(cpu.gpr[1], 0, "instruction did not run");
    assert_eq!(exc_code(&cpu), EXC_INT);
    assert_ne!(cpu.cop0[COP0_CAUSE] & CAUSE_IP2, 0);
    assert_eq!(cpu.cop0[COP0_EPC], KBASE);
    assert_eq!(cpu.cop0[COP0_SR] & 0x3F, 0b00_01_00);
    assert_eq!(cpu.pc, GENERAL_VECTOR);
}

#[test]
fn interrupt_needs_iec_and_mask() {
    for sr in [1 << 10, SR_IEC | (1 << 11), SR_IEC] {
        let (mut cpu, mut bus) = setup(&[addiu(1, 0, 1)]);
        cpu.cop0[COP0_SR] = sr;
        bus.irq = true;
        cpu.step(&mut bus);
        assert_eq!(cpu.gpr[1], 1, "sr {sr:#x}");
        assert_ne!(cpu.cop0[COP0_CAUSE] & CAUSE_IP2, 0, "IP2 mirrors the line");
    }
    let (mut cpu, mut bus) = setup(&[NOP]);
    cpu.cop0[COP0_CAUSE] = CAUSE_IP2;
    bus.irq = false;
    cpu.step(&mut bus);
    assert_eq!(
        cpu.cop0[COP0_CAUSE] & CAUSE_IP2,
        0,
        "IP2 follows the line down"
    );
}

#[test]
fn software_interrupt_via_cause() {
    let (mut cpu, mut bus) = setup(&[mtc0(1, 13), NOP]);
    cpu.cop0[COP0_SR] = SR_IEC | (1 << 8);
    cpu.gpr[1] = 1 << 8;
    run(&mut cpu, &mut bus, 2);
    assert_eq!(exc_code(&cpu), EXC_INT);
    assert_eq!(cpu.cop0[COP0_EPC], KBASE + 4);
}

#[test]
fn interrupt_in_delay_slot_points_at_branch() {
    let (mut cpu, mut bus) = setup(&[i(0x04, 0, 0, 8), addiu(1, 0, 1)]);
    cpu.cop0[COP0_SR] = SR_IEC | (1 << 10);
    cpu.step(&mut bus);
    bus.irq = true;
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr[1], 0);
    assert_ne!(cpu.cop0[COP0_CAUSE] & CAUSE_BD, 0);
    assert_eq!(cpu.cop0[COP0_EPC], KBASE);
}

#[test]
fn interrupt_lets_the_pending_load_land() {
    let (mut cpu, mut bus) = setup(&[lw(1, 0x100, 0), NOP]);
    bus.w32(0x100, 0x42);
    cpu.cop0[COP0_SR] = SR_IEC | (1 << 10);
    cpu.step(&mut bus);
    bus.irq = true;
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr[1], 0x42);
    assert_eq!(cpu.load_reg, 0);
}

// ---- savestate / misc --------------------------------------------------------------------------

#[test]
fn savestate_round_trip_keeps_pending_load() {
    let (mut cpu, mut bus) = setup(&[lw(1, 0x100, 0), addu(2, 1, 0), addu(3, 1, 0)]);
    bus.w32(0x100, 0xCAFE);
    cpu.hi = 1;
    cpu.lo = 2;
    cpu.step(&mut bus);
    let mut w = aruan_snap::Writer::new();
    cpu.save(&mut w);
    let mut other = Iop::new();
    other.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    run(&mut other, &mut bus, 2);
    assert_eq!(other.gpr[2], 0);
    assert_eq!(other.gpr[3], 0xCAFE);
    assert_eq!((other.hi, other.lo), (1, 2));
    // Truncated or foreign data is refused.
    assert!(
        Iop::new()
            .load(&mut aruan_snap::Reader::new(&w.buf[..10]))
            .is_err()
    );
    assert!(
        Iop::new()
            .load(&mut aruan_snap::Reader::new(&[0u8; 8]))
            .is_err()
    );
}

#[test]
fn jump_to_clears_delay_state() {
    let (mut cpu, mut bus) = setup(&[i(0x04, 0, 0, 8), NOP]);
    cpu.step(&mut bus);
    assert!(cpu.in_delay);
    cpu.jump_to(0x8000_0100);
    assert!(!cpu.in_delay);
    assert_eq!(cpu.next_pc, 0x8000_0104);
}

#[test]
fn disassembler_samples() {
    assert_eq!(disasm(0, 0), "nop");
    assert_eq!(disasm(addiu(29, 29, -16), 0), "addiu sp, sp, -16");
    assert_eq!(disasm(lw(31, 12, 29), 0), "lw ra, 12(sp)");
    assert_eq!(disasm(r(0x08, 31, 0, 0, 0), 0), "jr ra");
    assert_eq!(
        disasm(i(0x04, 1, 2, 0xFFFF), 0x8000_1000),
        "beq at, v0, 0x80001000"
    );
    assert_eq!(disasm(jx(0x03, 0x0000_2000), 0x8000_1000), "jal 0x80002000");
    assert_eq!(disasm(mfc0(26, 13), 0), "mfc0 k0, $13");
    assert_eq!(disasm(RFE, 0), "rfe");
    assert_eq!(disasm(i(0x0F, 0, 8, 0x1F80), 0), "lui t0, 0x1f80");
    assert_eq!(disasm(i(0x01, 4, 0x11, 1), 0), "bgezal a0, 0x00000008");
    assert_eq!(disasm(SYSCALL, 0), "syscall 0x0");
    assert_eq!(disasm(0xFC00_0000, 0), ".word 0xfc000000");
}
