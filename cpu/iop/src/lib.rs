//! Interpreter for the PlayStation 2 I/O processor: an LSI LR33300-family
//! MIPS R3000A core running the MIPS I instruction set, little-endian, with
//! the system control coprocessor (COP0) and no FPU / GTE.
//!
//! Written from the MIPS I / R3000A architecture documentation: load and
//! branch delay slots, the exception model (KU/IE stack, BEV vectors, EPC /
//! BD / BadVAddr), the isolated cache and the HI/LO multiply-divide unit.
//! The crate knows nothing about the memory map: every access goes through
//! [`IopBus`] with a physical address.

mod disasm;
#[cfg(test)]
mod tests;

pub use disasm::disasm;

/// Memory and interrupt interface the CPU runs against.
///
/// Addresses are PHYSICAL: the KUSEG / KSEG0 / KSEG1 segment bits are
/// stripped (`addr & 0x1FFF_FFFF`), except the cache-control window at
/// 0xFFFE_0000 and above, which is passed through unmasked.
pub trait IopBus {
    fn read8(&mut self, addr: u32) -> u8;
    fn read16(&mut self, addr: u32) -> u16;
    fn read32(&mut self, addr: u32) -> u32;
    fn write8(&mut self, addr: u32, v: u8);
    fn write16(&mut self, addr: u32, v: u16);
    fn write32(&mut self, addr: u32, v: u32);
    /// Level of the external interrupt line wired to Cause.IP2.
    fn irq_pending(&mut self) -> bool;
}

// ---- COP0 register numbers -------------------------------------------------

pub const COP0_BPC: usize = 3;
pub const COP0_BDA: usize = 5;
pub const COP0_JUMPDEST: usize = 6;
pub const COP0_DCIC: usize = 7;
pub const COP0_BADVADDR: usize = 8;
pub const COP0_BDAM: usize = 9;
pub const COP0_BPCM: usize = 11;
pub const COP0_SR: usize = 12;
pub const COP0_CAUSE: usize = 13;
pub const COP0_EPC: usize = 14;
pub const COP0_PRID: usize = 15;

// ---- Status register bits --------------------------------------------------

/// Current interrupt enable.
pub const SR_IEC: u32 = 1 << 0;
/// Current kernel/user mode (1 = user).
pub const SR_KUC: u32 = 1 << 1;
/// Interrupt mask IM0..IM7.
pub const SR_IM: u32 = 0xFF << 8;
/// Isolate cache: stores do not reach memory.
pub const SR_ISC: u32 = 1 << 16;
/// Bootstrap exception vectors.
pub const SR_BEV: u32 = 1 << 22;
/// Coprocessor usable bit for coprocessor `z` is `SR_CU0 << z`.
pub const SR_CU0: u32 = 1 << 28;

// ---- Cause register --------------------------------------------------------

pub const CAUSE_BD: u32 = 1 << 31;
/// Software interrupt bits IP0/IP1, the only writable Cause bits.
pub const CAUSE_SW: u32 = 0x300;
/// Hardware interrupt 0 (IP2), driven by [`IopBus::irq_pending`].
pub const CAUSE_IP2: u32 = 1 << 10;

// ---- Exception codes -------------------------------------------------------

pub const EXC_INT: u32 = 0;
pub const EXC_ADEL: u32 = 4;
pub const EXC_ADES: u32 = 5;
pub const EXC_IBE: u32 = 6;
pub const EXC_DBE: u32 = 7;
pub const EXC_SYS: u32 = 8;
pub const EXC_BP: u32 = 9;
pub const EXC_RI: u32 = 10;
pub const EXC_CPU: u32 = 11;
pub const EXC_OV: u32 = 12;

// ---- Vectors ---------------------------------------------------------------

pub const RESET_VECTOR: u32 = 0xBFC0_0000;
pub const GENERAL_VECTOR: u32 = 0x8000_0080;
pub const GENERAL_VECTOR_BEV: u32 = 0xBFC0_0180;

// ---- Assumptions -----------------------------------------------------------

/// Assumption: the PRId value reported by the IOP (implementation 0,
/// revision 0x1F). Not found in a manual; read-only to software.
pub const PRID_VALUE: u32 = 0x0000_001F;

/// Assumption: cycles every instruction costs (single-issue pipeline, cache
/// hits, no bus wait states — the bus does not report wait states).
pub const BASE_CYCLES: u32 = 1;
/// Assumption: MULT/MULTU latency (R3000A manuals give 12 cycles).
pub const MULT_CYCLES: u64 = 12;
/// Assumption: DIV/DIVU latency (R3000A manuals give 35 cycles).
pub const DIV_CYCLES: u64 = 35;
/// Assumption: cycles charged for taking an interrupt (the step only
/// redirects to the vector; the handler runs from the next step).
pub const INTERRUPT_CYCLES: u32 = 1;

const SNAP_MAGIC: u32 = 0x3150_4F49; // "IOP1"

/// The IOP CPU state. Every field is public so the system can run HLE
/// routines by inspecting `pc` before [`Iop::step`] and writing registers
/// (use [`Iop::jump_to`] to redirect execution cleanly).
#[derive(Clone, Debug)]
pub struct Iop {
    pub gpr: [u32; 32],
    pub hi: u32,
    pub lo: u32,
    /// Address of the next instruction to execute.
    pub pc: u32,
    /// Address of the instruction after it (a branch target once a taken
    /// branch has executed).
    pub next_pc: u32,
    /// The instruction at `pc` sits in a branch delay slot.
    pub in_delay: bool,
    pub cop0: [u32; 32],
    /// Total cycles executed.
    pub cycles: u64,
    /// Load still in its delay slot: register (0 = none) and value. It
    /// lands after the next instruction has read its operands.
    pub load_reg: u8,
    pub load_val: u32,
    /// Cycle at which the multiply/divide unit has its result ready.
    pub muldiv_ready: u64,
    // Per-step scratch: the previous instruction's load, landing at the end
    // of this one unless this one writes the register itself.
    commit_reg: u8,
    commit_val: u32,
}

impl Default for Iop {
    fn default() -> Self {
        Self::new()
    }
}

/// Virtual to physical address as seen by the bus.
#[inline]
pub fn phys(addr: u32) -> u32 {
    if addr >= 0xFFFE_0000 {
        addr
    } else {
        addr & 0x1FFF_FFFF
    }
}

/// A faulting instruction: exception code in bits 0..8, the coprocessor
/// number (Cause.CE) in bits 8..10.
type Exc = Result<(), u32>;

impl Iop {
    /// CPU in its reset state: PC at the reset vector, kernel mode,
    /// interrupts off, bootstrap vectors selected.
    pub fn new() -> Self {
        let mut cop0 = [0u32; 32];
        cop0[COP0_SR] = SR_BEV;
        cop0[COP0_PRID] = PRID_VALUE;
        Self {
            gpr: [0; 32],
            hi: 0,
            lo: 0,
            pc: RESET_VECTOR,
            next_pc: RESET_VECTOR.wrapping_add(4),
            in_delay: false,
            cop0,
            cycles: 0,
            load_reg: 0,
            load_val: 0,
            muldiv_ready: 0,
            commit_reg: 0,
            commit_val: 0,
        }
    }

    /// Reset: same as a fresh CPU, cycle counter kept.
    pub fn reset(&mut self) {
        let cycles = self.cycles;
        *self = Self::new();
        self.cycles = cycles;
    }

    /// Continue execution at `addr` (no delay slot pending). For HLE
    /// returns: `iop.jump_to(iop.gpr[31])`.
    pub fn jump_to(&mut self, addr: u32) {
        self.pc = addr;
        self.next_pc = addr.wrapping_add(4);
        self.in_delay = false;
    }

    /// Execute one instruction (or take a pending interrupt) and return
    /// the cycles it cost.
    pub fn step(&mut self, bus: &mut impl IopBus) -> u32 {
        if bus.irq_pending() {
            self.cop0[COP0_CAUSE] |= CAUSE_IP2;
        } else {
            self.cop0[COP0_CAUSE] &= !CAUSE_IP2;
        }
        let sr = self.cop0[COP0_SR];
        if sr & SR_IEC != 0 && sr & self.cop0[COP0_CAUSE] & SR_IM != 0 {
            // The instruction at pc has not run: EPC points at it (or at
            // its branch when it is a delay slot). The previous
            // instruction's load still completes.
            if self.load_reg != 0 {
                self.gpr[self.load_reg as usize] = self.load_val;
            }
            self.load_reg = 0;
            let (pc, bd) = (self.pc, self.in_delay);
            self.enter_exception(EXC_INT, pc, bd);
            self.cycles += INTERRUPT_CYCLES as u64;
            return INTERRUPT_CYCLES;
        }

        let pc = self.pc;
        let bd = self.in_delay;
        self.commit_reg = self.load_reg;
        self.commit_val = self.load_val;
        self.load_reg = 0;
        self.pc = self.next_pc;
        self.next_pc = self.next_pc.wrapping_add(4);
        self.in_delay = false;

        let mut cost = BASE_CYCLES;
        let res = if pc & 3 != 0 || (self.user_mode() && pc & 0x8000_0000 != 0) {
            self.cop0[COP0_BADVADDR] = pc;
            Err(EXC_ADEL)
        } else {
            let op = bus.read32(phys(pc));
            self.exec(op, bus, &mut cost)
        };

        // The previous instruction's load lands now, unless this
        // instruction overwrote the register itself.
        if self.commit_reg != 0 {
            self.gpr[self.commit_reg as usize] = self.commit_val;
        }
        self.commit_reg = 0;

        if let Err(e) = res {
            self.load_reg = 0;
            self.enter_exception(e, pc, bd);
        }
        self.cycles += cost as u64;
        cost
    }

    #[inline]
    fn user_mode(&self) -> bool {
        self.cop0[COP0_SR] & SR_KUC != 0
    }

    /// Exception entry: push the KU/IE stack, fill Cause / EPC, jump to the
    /// vector selected by BEV. `e` = code | CE << 8; `at` = address of the
    /// instruction that did not complete; `bd` = it is a delay slot.
    fn enter_exception(&mut self, e: u32, at: u32, bd: bool) {
        let sr = self.cop0[COP0_SR];
        self.cop0[COP0_SR] = (sr & !0x3F) | ((sr << 2) & 0x3C);
        let mut cause = self.cop0[COP0_CAUSE] & 0x0000_FF00;
        cause |= (e & 0x1F) << 2;
        cause |= ((e >> 8) & 3) << 28;
        if bd {
            cause |= CAUSE_BD;
            self.cop0[COP0_EPC] = at.wrapping_sub(4);
        } else {
            self.cop0[COP0_EPC] = at;
        }
        self.cop0[COP0_CAUSE] = cause;
        let vector = if sr & SR_BEV != 0 {
            GENERAL_VECTOR_BEV
        } else {
            GENERAL_VECTOR
        };
        self.jump_to(vector);
    }

    // ---- register write paths -------------------------------------------

    /// ALU write: lands at once and cancels a pending load of the same
    /// register (the later write wins).
    #[inline]
    fn set(&mut self, r: u32, v: u32) {
        if r != 0 {
            self.gpr[r as usize] = v;
            if self.commit_reg as u32 == r {
                self.commit_reg = 0;
            }
        }
    }

    /// Delayed write (loads, MFC0): visible from the instruction after the
    /// next. A second load to the same register in the slot wins.
    #[inline]
    fn set_delayed(&mut self, r: u32, v: u32) {
        if r != 0 {
            if self.commit_reg as u32 == r {
                self.commit_reg = 0;
            }
            self.load_reg = r as u8;
            self.load_val = v;
        }
    }

    /// Value of `r` including a load still in flight (LWL/LWR merge with
    /// it, which is what lets an LWL/LWR pair run back to back).
    #[inline]
    fn reg_fwd(&self, r: u32) -> u32 {
        if r != 0 && self.commit_reg as u32 == r {
            self.commit_val
        } else {
            self.gpr[r as usize]
        }
    }

    #[inline]
    fn branch(&mut self, taken: bool, off: u32) {
        self.in_delay = true;
        if taken {
            // `pc` already holds the delay slot address.
            self.next_pc = self.pc.wrapping_add(off << 2);
        }
    }

    #[inline]
    fn jump(&mut self, target: u32) {
        self.in_delay = true;
        self.next_pc = target;
    }

    // ---- memory ----------------------------------------------------------

    #[inline]
    fn check_data(&mut self, addr: u32, align: u32, code: u32) -> Exc {
        if addr & align != 0 || (self.user_mode() && addr & 0x8000_0000 != 0) {
            self.cop0[COP0_BADVADDR] = addr;
            return Err(code);
        }
        Ok(())
    }

    #[inline]
    fn isolated(&self) -> bool {
        self.cop0[COP0_SR] & SR_ISC != 0
    }

    /// Coprocessor `z` usable? COP0 is always usable in kernel mode.
    #[inline]
    fn cop_check(&self, z: u32) -> Exc {
        let sr = self.cop0[COP0_SR];
        if (z == 0 && sr & SR_KUC == 0) || sr & (SR_CU0 << z) != 0 {
            Ok(())
        } else {
            Err(EXC_CPU | z << 8)
        }
    }

    #[inline]
    fn mdu_stall(&self) -> u32 {
        self.muldiv_ready.saturating_sub(self.cycles) as u32
    }

    // ---- execution ---------------------------------------------------------

    fn exec(&mut self, op: u32, bus: &mut impl IopBus, cost: &mut u32) -> Exc {
        let rs = (op >> 21) & 31;
        let rt = (op >> 16) & 31;
        let rd = (op >> 11) & 31;
        let sa = (op >> 6) & 31;
        let imm = op & 0xFFFF;
        let simm = imm as u16 as i16 as i32 as u32;
        let s = self.gpr[rs as usize];
        let t = self.gpr[rt as usize];
        match op >> 26 {
            0x00 => match op & 0x3F {
                0x00 => self.set(rd, t << sa),
                0x02 => self.set(rd, t >> sa),
                0x03 => self.set(rd, ((t as i32) >> sa) as u32),
                0x04 => self.set(rd, t << (s & 31)),
                0x06 => self.set(rd, t >> (s & 31)),
                0x07 => self.set(rd, ((t as i32) >> (s & 31)) as u32),
                0x08 => self.jump(s),
                0x09 => {
                    let link = self.pc.wrapping_add(4);
                    self.jump(s);
                    self.set(rd, link);
                }
                0x0C => return Err(EXC_SYS),
                0x0D => return Err(EXC_BP),
                0x10 => {
                    *cost += self.mdu_stall();
                    self.set(rd, self.hi);
                }
                0x11 => self.hi = s,
                0x12 => {
                    *cost += self.mdu_stall();
                    self.set(rd, self.lo);
                }
                0x13 => self.lo = s,
                0x18 => {
                    let p = (s as i32 as i64).wrapping_mul(t as i32 as i64) as u64;
                    self.hi = (p >> 32) as u32;
                    self.lo = p as u32;
                    self.muldiv_ready = self.cycles + MULT_CYCLES;
                }
                0x19 => {
                    let p = (s as u64) * (t as u64);
                    self.hi = (p >> 32) as u32;
                    self.lo = p as u32;
                    self.muldiv_ready = self.cycles + MULT_CYCLES;
                }
                0x1A => {
                    let (n, d) = (s as i32, t as i32);
                    if d == 0 {
                        // Measured R3000 behaviour (the manuals call it
                        // undefined): HI = dividend, LO = -1 or +1.
                        self.hi = s;
                        self.lo = if n >= 0 { 0xFFFF_FFFF } else { 1 };
                    } else if n == i32::MIN && d == -1 {
                        self.hi = 0;
                        self.lo = 0x8000_0000;
                    } else {
                        self.hi = (n % d) as u32;
                        self.lo = (n / d) as u32;
                    }
                    self.muldiv_ready = self.cycles + DIV_CYCLES;
                }
                0x1B => {
                    if t == 0 {
                        self.hi = s;
                        self.lo = 0xFFFF_FFFF;
                    } else {
                        self.hi = s % t;
                        self.lo = s / t;
                    }
                    self.muldiv_ready = self.cycles + DIV_CYCLES;
                }
                0x20 => match (s as i32).checked_add(t as i32) {
                    Some(v) => self.set(rd, v as u32),
                    None => return Err(EXC_OV),
                },
                0x21 => self.set(rd, s.wrapping_add(t)),
                0x22 => match (s as i32).checked_sub(t as i32) {
                    Some(v) => self.set(rd, v as u32),
                    None => return Err(EXC_OV),
                },
                0x23 => self.set(rd, s.wrapping_sub(t)),
                0x24 => self.set(rd, s & t),
                0x25 => self.set(rd, s | t),
                0x26 => self.set(rd, s ^ t),
                0x27 => self.set(rd, !(s | t)),
                0x2A => self.set(rd, ((s as i32) < (t as i32)) as u32),
                0x2B => self.set(rd, (s < t) as u32),
                _ => return Err(EXC_RI),
            },
            0x01 => {
                // Bit 16 selects GE/LT; bit 20 (with bits 19..17 clear)
                // selects the linking form. The link is written whether or
                // not the branch is taken.
                let ge = rt & 1 != 0;
                let taken = ((s as i32) >= 0) == ge;
                if rt & 0x1E == 0x10 {
                    let link = self.pc.wrapping_add(4);
                    self.set(31, link);
                }
                self.branch(taken, simm);
            }
            0x02 => self.jump((self.pc & 0xF000_0000) | ((op & 0x03FF_FFFF) << 2)),
            0x03 => {
                let link = self.pc.wrapping_add(4);
                self.jump((self.pc & 0xF000_0000) | ((op & 0x03FF_FFFF) << 2));
                self.set(31, link);
            }
            0x04 => self.branch(s == t, simm),
            0x05 => self.branch(s != t, simm),
            0x06 => self.branch((s as i32) <= 0, simm),
            0x07 => self.branch((s as i32) > 0, simm),
            0x08 => match (s as i32).checked_add(simm as i32) {
                Some(v) => self.set(rt, v as u32),
                None => return Err(EXC_OV),
            },
            0x09 => self.set(rt, s.wrapping_add(simm)),
            0x0A => self.set(rt, ((s as i32) < (simm as i32)) as u32),
            0x0B => self.set(rt, (s < simm) as u32),
            0x0C => self.set(rt, s & imm),
            0x0D => self.set(rt, s | imm),
            0x0E => self.set(rt, s ^ imm),
            0x0F => self.set(rt, imm << 16),
            0x10 => {
                self.cop_check(0)?;
                if rs & 0x10 != 0 {
                    match op & 0x3F {
                        0x10 => {
                            // RFE: pop the KU/IE stack; KUo/IEo stay.
                            let sr = self.cop0[COP0_SR];
                            self.cop0[COP0_SR] = (sr & !0x0F) | ((sr >> 2) & 0x0F);
                        }
                        // Assumption: TLB operations (no TLB on this core)
                        // and unknown cofuns are reserved.
                        _ => return Err(EXC_RI),
                    }
                } else {
                    match rs {
                        0x00 => {
                            let v = self.cop0[rd as usize];
                            self.set_delayed(rt, v);
                        }
                        0x04 => self.mtc0(rd, t),
                        // Assumption: CFC0/CTC0/BC0x are reserved.
                        _ => return Err(EXC_RI),
                    }
                }
            }
            0x11..=0x13 | 0x30..=0x33 | 0x38..=0x3B => {
                self.cop_check((op >> 26) & 3)?;
                // Assumption: with the CU bit set there is still no
                // coprocessor attached, so the instruction is reserved.
                return Err(EXC_RI);
            }
            0x20 => {
                let a = s.wrapping_add(simm);
                self.check_data(a, 0, EXC_ADEL)?;
                let v = bus.read8(phys(a)) as i8 as i32 as u32;
                self.set_delayed(rt, v);
            }
            0x21 => {
                let a = s.wrapping_add(simm);
                self.check_data(a, 1, EXC_ADEL)?;
                let v = bus.read16(phys(a)) as i16 as i32 as u32;
                self.set_delayed(rt, v);
            }
            0x22 => {
                let a = s.wrapping_add(simm);
                self.check_data(a, 0, EXC_ADEL)?;
                let w = bus.read32(phys(a & !3));
                let cur = self.reg_fwd(rt);
                let v = match a & 3 {
                    0 => (cur & 0x00FF_FFFF) | (w << 24),
                    1 => (cur & 0x0000_FFFF) | (w << 16),
                    2 => (cur & 0x0000_00FF) | (w << 8),
                    _ => w,
                };
                self.set_delayed(rt, v);
            }
            0x23 => {
                let a = s.wrapping_add(simm);
                self.check_data(a, 3, EXC_ADEL)?;
                let v = bus.read32(phys(a));
                self.set_delayed(rt, v);
            }
            0x24 => {
                let a = s.wrapping_add(simm);
                self.check_data(a, 0, EXC_ADEL)?;
                let v = bus.read8(phys(a)) as u32;
                self.set_delayed(rt, v);
            }
            0x25 => {
                let a = s.wrapping_add(simm);
                self.check_data(a, 1, EXC_ADEL)?;
                let v = bus.read16(phys(a)) as u32;
                self.set_delayed(rt, v);
            }
            0x26 => {
                let a = s.wrapping_add(simm);
                self.check_data(a, 0, EXC_ADEL)?;
                let w = bus.read32(phys(a & !3));
                let cur = self.reg_fwd(rt);
                let v = match a & 3 {
                    0 => w,
                    1 => (cur & 0xFF00_0000) | (w >> 8),
                    2 => (cur & 0xFFFF_0000) | (w >> 16),
                    _ => (cur & 0xFFFF_FF00) | (w >> 24),
                };
                self.set_delayed(rt, v);
            }
            0x28 => {
                let a = s.wrapping_add(simm);
                self.check_data(a, 0, EXC_ADES)?;
                if !self.isolated() {
                    bus.write8(phys(a), t as u8);
                }
            }
            0x29 => {
                let a = s.wrapping_add(simm);
                self.check_data(a, 1, EXC_ADES)?;
                if !self.isolated() {
                    bus.write16(phys(a), t as u16);
                }
            }
            0x2A => {
                // SWL: the high-order bytes of rt go to the addressed byte
                // and the bytes below it (little-endian). Only the touched
                // bytes are written.
                let a = s.wrapping_add(simm);
                self.check_data(a, 0, EXC_ADES)?;
                if !self.isolated() {
                    let k = a & 3;
                    let base = a & !3;
                    if k == 3 {
                        bus.write32(phys(base), t);
                    } else {
                        for i in 0..=k {
                            bus.write8(phys(base + i), (t >> (8 * (3 - k + i))) as u8);
                        }
                    }
                }
            }
            0x2B => {
                let a = s.wrapping_add(simm);
                self.check_data(a, 3, EXC_ADES)?;
                if !self.isolated() {
                    bus.write32(phys(a), t);
                }
            }
            0x2E => {
                // SWR: the low-order bytes of rt go to the addressed byte
                // and the bytes above it.
                let a = s.wrapping_add(simm);
                self.check_data(a, 0, EXC_ADES)?;
                if !self.isolated() {
                    let k = a & 3;
                    let base = a & !3;
                    if k == 0 {
                        bus.write32(phys(base), t);
                    } else {
                        for i in k..4 {
                            bus.write8(phys(base + i), (t >> (8 * (i - k))) as u8);
                        }
                    }
                }
            }
            _ => return Err(EXC_RI),
        }
        Ok(())
    }

    fn mtc0(&mut self, rd: u32, v: u32) {
        match rd as usize {
            COP0_CAUSE => {
                let c = self.cop0[COP0_CAUSE];
                self.cop0[COP0_CAUSE] = (c & !CAUSE_SW) | (v & CAUSE_SW);
            }
            // Read-only: PRId. Assumption: BadVAddr is read-only too.
            COP0_PRID | COP0_BADVADDR => {}
            r => self.cop0[r] = v,
        }
    }

    // ---- savestate -----------------------------------------------------------

    pub fn save(&self, w: &mut aruan_snap::Writer) {
        w.u32(SNAP_MAGIC);
        w.u32s(&self.gpr);
        w.u32(self.hi);
        w.u32(self.lo);
        w.u32(self.pc);
        w.u32(self.next_pc);
        w.bool(self.in_delay);
        w.u32s(&self.cop0);
        w.u64(self.cycles);
        w.u8(self.load_reg);
        w.u32(self.load_val);
        w.u64(self.muldiv_ready);
    }

    pub fn load(&mut self, r: &mut aruan_snap::Reader) -> Result<(), String> {
        let magic = r.u32()?;
        if magic != SNAP_MAGIC {
            // Kernel snapshots prefix the CPU block with "IOPK".
            if magic == 0x4B50_4F49 {
                return Err(
                    "IOP savestate: this snapshot uses the built-in IOP kernel; boot without a BIOS"
                        .into(),
                );
            }
            return Err("IOP savestate: bad magic".into());
        }
        let gpr: [u32; 32] = r
            .u32s()?
            .try_into()
            .map_err(|_| "IOP savestate: bad GPR count".to_string())?;
        let hi = r.u32()?;
        let lo = r.u32()?;
        let pc = r.u32()?;
        let next_pc = r.u32()?;
        let in_delay = r.bool()?;
        let cop0: [u32; 32] = r
            .u32s()?
            .try_into()
            .map_err(|_| "IOP savestate: bad COP0 count".to_string())?;
        let cycles = r.u64()?;
        let load_reg = r.u8()?;
        if load_reg >= 32 {
            return Err("IOP savestate: bad load register".into());
        }
        let load_val = r.u32()?;
        let muldiv_ready = r.u64()?;
        *self = Self {
            gpr,
            hi,
            lo,
            pc,
            next_pc,
            in_delay,
            cop0,
            cycles,
            load_reg,
            load_val,
            muldiv_ready,
            commit_reg: 0,
            commit_val: 0,
        };
        self.gpr[0] = 0;
        Ok(())
    }
}
