//! Hot EE and IOP blocks. Each machine exclusively leases its code, never serialized.
//! Native code accepts a GPR file and validated RAM offsets. All possible
//! faults are checked before entry. MMIO and exceptional instructions run
//! through the interpreter, including branches with unsafe delay slots.
use crate::bus::{Bus, RAM_MASK, RAM_WINDOW_END, ROM_BASE};
use aruanps2_ee::{Ee, Inst, Op, decode};
use dynasmrt::{
    AssemblyOffset, DynasmApi, DynasmLabelApi, ExecutableBuffer, dynasm, VecAssembler, x64::X64Relocation, mmap::MutableBuffer,
};
mod alloc;
const SIZE: usize = 8192;
const WAYS: usize = 4;
const MAX: usize = 24;
struct Access {
    base: u8,
    offset: u32,
    size: u8,
    span: u16,
    store: bool,
}
#[derive(Default)]
struct Prefix {
    hits: u8,
    native: Option<Box<Block>>,
}
// Position-independent native blocks share pages to improve instruction
// TLB locality. Only this machine can invoke the code, synchronously.
// A slab is writable only during compilation, never during execution.
use std::sync::Arc;
struct Native {
    slab: usize,
    offset: AssemblyOffset,
    _lease: Arc<()>,
}
struct Slab {
    code: Option<ExecutableBuffer>,
    lease: Arc<()>,
}
#[derive(Default)]
struct Arena { slabs: Vec<Slab>, current: usize }
impl Arena {
    fn install(&mut self, bytes: Vec<u8>) -> Option<Native> {
        const SIZE: usize = 16384;
        let fits = self.slabs.get(self.current).and_then(|s| s.code.as_ref())
            .is_some_and(|c| c.len().next_multiple_of(16) + bytes.len() <= c.size());
        let index = if fits {
            self.current
        } else {
            // Reclaim slabs only after every block and prefix has expired.
            if let Some(i) = self.slabs.iter().position(|s| Arc::strong_count(&s.lease) == 1) {
                self.slabs[i].code = None;
                i
            } else {
                self.slabs.push(Slab { code: None, lease: Arc::new(()) });
                self.slabs.len()-1
            }
        };
        self.current = index;
        let slab = &mut self.slabs[index];
        let mut buf = match slab.code.take() {
            Some(code) => code.make_mut().ok()?,
            None => MutableBuffer::new(SIZE.max(bytes.len())).ok()?,
        };
        let start = buf.len().next_multiple_of(16);
        buf.set_len(start + bytes.len());
        buf[start..].copy_from_slice(&bytes);
        slab.code = Some(buf.make_exec().ok()?);
        Some(Native { slab: index, offset: AssemblyOffset(start), _lease: slab.lease.clone() })
    }

    #[inline]
    fn address(&self, native: &Native) -> Option<*const u8> {
        Some(self.slabs[native.slab].code.as_ref()?.ptr(native.offset))
    }
}
#[derive(Clone,Copy)]
enum Timed {
    Multiply { pipe: usize, write: bool },
    Cop0 { rd: usize, word: u32 },
}
struct Block {
    timed: Option<(u32,Timed)>,
    prefixes: Vec<Prefix>,
    code: Option<Native>,
    words: Vec<u8>,
    access: Vec<Access>,
    repeat: bool,
    linked: bool,
    loop_base: Option<(usize, u32)>,
    fpu: bool,
    fpu_dependencies: u32,
    vu: bool,
    interlock: bool,
    upper: Vec<aruanps2_vu::Macro>,
}
#[derive(Default)]
struct Entry {
    pc: u32,
    hot: u8,
    block: Option<Box<Block>>,
}
// Auto constructs the game before retiring the firmware machine.
// Separate CPU arenas prevent the game from evicting firmware on stop.
// No native pointer is stored on disk or shared with a running machine.
// A matching PC is only a hint. Every entry still passes its code guard.
type Spill = std::collections::HashMap<u32,Entry>;
struct Warm {
    arena: Arena,
    entries: Box<[Entry]>,
    spill: Spill,
}
type Pool = std::sync::Mutex<Option<Warm>>;
static EE: Pool = Pool::new(None);
static BIOS_EE: Pool = Pool::new(None);
static IOP: Pool = Pool::new(None);
static BIOS_IOP: Pool = Pool::new(None);
const SPILL_MAX: usize = 32768;

#[derive(Default)]
struct Stats {
    compiled: u64,
    elapsed: std::time::Duration,
    restored: usize,
}
pub struct Cache {
    pool: Option<&'static Pool>,
    spill: Spill,
    stats: Option<Stats>,
    arena: Arena,
    entries: Box<[Entry]>,
    enabled: bool,
}
// Short blocks dominate dispatch. Avoid a library call for their byte
// guard, while still catching self-modification and page remaps.
#[inline(always)]
fn unchanged(bytes: &[u8], words: &[u8]) -> bool {
    match words.len() {
        4 => bytes.get(..4) == Some(words),
        8 => bytes.get(..8) == Some(words),
        12 => bytes.get(..12) == Some(words),
        16 => bytes.get(..16) == Some(words),
        _ => bytes.starts_with(words),
    }
}
impl Drop for Cache {
    fn drop(&mut self) {
        let Some(pool) = self.pool else { return };
        let mut count = 0;
        for e in self.entries.iter_mut() {
            if e.block.is_none() { *e = Entry::default(); } else { count+=1; }
        }
        count += self.spill.len();
        if let Some(stats) = &self.stats {
            eprintln!("{} JIT restored={} compiled={} translation_ms={:.2} retained={} spill={} slabs={}",
                if std::ptr::eq(pool,&EE) {"EE"} else if std::ptr::eq(pool,&BIOS_EE) {"BIOS-EE"} else if std::ptr::eq(pool,&BIOS_IOP) {"BIOS-IOP"} else {"IOP"}, stats.restored,
                stats.compiled,stats.elapsed.as_secs_f64()*1000.,count,self.spill.len(),self.arena.slabs.len());
        }
        // Never let an empty temporary machine displace a useful arena.
        // Cap retained executable memory at 32 MiB per processor.
        if count == 0 || self.arena.slabs.len() > 2048 { return; }
        let warm = Warm { arena:std::mem::take(&mut self.arena),
            entries:std::mem::take(&mut self.entries), spill:std::mem::take(&mut self.spill) };
        if let Ok(mut idle) = pool.lock() {
            let previous = idle.replace(warm);
            drop(idle);
            drop(previous);
        }
    }
}

impl Cache {
    pub fn ee(firmware: bool) -> Self {
        Self::session(if firmware { &BIOS_EE } else { &EE })
    }
    pub fn firmware_iop() -> Self {
        Self::session(&BIOS_IOP)
    }
    fn session(pool: &'static Pool) -> Self {
        if cfg!(test) || std::env::var_os("ARUANPS2_COLD_JIT").is_some()
            || std::env::var_os("ARUANPS2_INTERPRETER").is_some() { return Self::new(); }
        Self::lease(pool)
    }
    fn lease(pool: &'static Pool) -> Self {
        let mut stats = std::env::var_os("ARUANPS2_JIT_STATS").map(|_| Stats::default());
        if let Some(w) = pool.lock().ok().and_then(|mut slot|slot.take()) {
            if let Some(s) = &mut stats {
                s.restored = w.entries.iter().filter(|e|e.block.is_some()).count()+w.spill.len();
            }
            return Self { arena:w.arena,entries:w.entries,spill:w.spill,enabled:true,pool:Some(pool),stats };
        }
        let mut c = Self::new();
        c.pool = Some(pool);
        c.stats = stats;
        c
    }
    /// Turns native blocks on or off (off = every instruction goes
    /// through the interpreter).
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }
    pub fn new() -> Self {
        Self {
            pool:None, spill:Spill::new(), stats:None,
            arena: Arena::default(),
            entries: (0..SIZE * WAYS).map(|_| Entry::default()).collect(),
            enabled: std::env::var_os("ARUANPS2_INTERPRETER").is_none(),
        }
    }
    // Keep the most recent block in the first way. A direct-mapped
    // table discarded native code whenever two hot loops shared a slot.
    #[inline]
    fn slot(&mut self, pc: u32) -> usize {
        let slot = ((pc >> 2) ^ (pc >> 15)) as usize & (SIZE - 1);
        if self.entries[slot].pc != pc {
            self.promote(slot, pc);
        }
        slot
    }

    #[cfg(test)]
    fn entry(&mut self, pc: u32) -> &mut Entry {
        let slot = self.slot(pc);
        &mut self.entries[slot]
    }

    #[cold]
    fn promote(&mut self, slot: usize, pc: u32) {
        let way = (1..WAYS).find(|&n| self.entries[slot + n * SIZE].pc == pc);
        let last = way.unwrap_or(WAYS - 1);
        if way.is_none() {
            let victim = &mut self.entries[slot + last * SIZE];
            let incoming = self.spill.remove(&pc).unwrap_or_else(|| Entry { pc, ..Entry::default() });
            let old = std::mem::replace(victim,incoming);
            if old.block.is_some() && self.spill.len()<SPILL_MAX {
                self.spill.insert(old.pc,old);
            }
        }
        for i in (1..=last).rev() {
            self.entries.swap(slot + i * SIZE, slot + (i - 1) * SIZE);
        }
    }

    #[cfg(test)]
    fn run(&mut self, cpu: &mut Ee, b: &mut Bus, end: u64) -> bool {
        let start = cpu.cycles;
        self.run_slice(cpu,b,end);
        cpu.cycles != start
    }

    /// True when the scheduler should recheck the horizon. False means
    /// the next instruction needs the interpreter, even if an earlier
    /// part of this chain ran natively. Avoid looking up that PC twice.
    #[inline]
    pub fn run_slice(&mut self, cpu: &mut Ee, b: &mut Bus, end: u64) -> bool {
        if !self.enabled || cpu.in_delay {
            return false;
        }
        // RAM-only blocks cannot change interrupt inputs or coprocessor
        // access. Share one timer budget and retire once per uninterrupted
        // chain. Recheck code bytes and data addresses on every entry.
        let mut pc = cpu.pc;
        // Only RAM/register operations can chain, so a translation is
        // stable until we exit to the interpreter or scheduler.
        let mut last_va = pc ^ 4096;
        let mut last_pa = 0u32;
        let mut budget = 0;
        let mut ran_total = 0;
        let mut stalls = 0;
        // Every memory operand consumes one preflight slot in program
        // order. Native code never reads the unused tail of this array.
        let mut offsets = [std::mem::MaybeUninit::<*mut u8>::uninit(); MAX];
        'blocks: loop {
            let slot = self.slot(pc);
            let e = &mut self.entries[slot];
            if e.hot < 12 {
                e.hot += 1;
                break 'blocks;
            }
            if e.hot == 255 {
                break 'blocks;
            }
            let a = if (pc ^ last_va) < 4096 {
                last_pa | (pc & 4095)
            } else {
                let Some((addr,false)) = cpu.native_address(pc,false) else { break };
                last_va = pc;
                last_pa = addr & !4095;
                addr
            };
            if pc & 3 != 0 {
                break 'blocks;
            }
            let len = ((4096 - (pc & 4095)) as usize).min(MAX * 4);
            let bytes = if a < RAM_WINDOW_END {
                let i = (a & RAM_MASK) as usize;
                b.ram.get(i..i + len)
            } else if (ROM_BASE..=0x1fff_ffff).contains(&a) {
                let i = (a - ROM_BASE) as usize;
                b.rom.get(i..i + len)
            } else {
                None
            };
            let Some(bytes) = bytes else { break };
            if e.block.is_none() {
                e.block = measured(&mut self.stats,&mut self.arena,pc, bytes, false).map(Box::new);
                if e.block.is_none() {
                    e.hot = 255;
                    break 'blocks;
                }
            }
            let block = e.block.as_deref_mut().unwrap();
            if !unchanged(bytes,&block.words) {
                *e = Entry::default();
                break 'blocks;
            }
            let count = (block.words.len() / 4 - block.upper.len()) as u32;
            if block.interlock && b.vu0.running() { break; }
            if block.fpu && !cpu.block_fpu_available(block.fpu_dependencies, ran_total + stalls) {
                break 'blocks;
            }
            if block.vu && cpu.cop0[aruanps2_ee::reg::STATUS] & aruanps2_ee::status::CU2 == 0 {
                break 'blocks;
            }
            if ran_total == 0 {
                let mut limit = end - cpu.cycles;
                if let Some(h) = &b.hle {
                    limit = limit.min(h.block_budget(cpu));
                }
                budget = cpu.block_budget(b.intc.int0(), b.dmac.int1(), limit);
            }
            // Repeatedly ending a time slice inside the same block is
            // common in polling loops. Cache only hot prefixes. The parent
            // byte check also invalidates every prefix on code changes.
            let (block, count) = if budget < count + (!block.upper.is_empty()) as u32 {
                if budget < 2 { break 'blocks; }
                let index = budget as usize - 2;
                if block.prefixes.len() <= index {
                    block.prefixes.resize_with(index + 1, Prefix::default);
                }
                let prefix = &mut block.prefixes[index];
                if prefix.hits < 64 {
                    prefix.hits += 1;
                    if prefix.hits == 64 {
                        // compile drops a branch lacking its delay slot.
                        prefix.native = measured(&mut self.stats,&mut self.arena,pc, &bytes[..budget as usize * 4], false).map(Box::new);
                    }
                }
                let Some(short) = prefix.native.as_deref() else { break 'blocks };
                (short, (short.words.len() / 4) as u32)
            } else { (&*block, count) };
            let mut status_word: u64;
            let mut direct = std::ptr::null_mut::<u8>();
            let ram = (b.ram.as_mut_ptr(), b.ram.len());
            let spr_bank = (cpu.scratchpad.as_mut_ptr(), cpu.scratchpad.len());
            let iop_bank = (b.iop_ram.as_mut_ptr(), b.iop_ram.len());
            for (dst, m) in offsets.iter_mut().zip(&block.access) {
                let va = cpu.gpr32(m.base as usize).wrapping_add(m.offset);
                // Quadword loads and stores discard the low four address bits.
                let va = if m.size == 16 { va & !15 } else { va };
                if m.span > m.size as u16 && (va & 4095) + m.span as u32 > 4096 {
                    break 'blocks;
                }
                let Some((pa, spr)) = cpu.native_address(va, m.store) else {
                    break 'blocks;
                };
                if pa & (m.size as u32 - 1) != 0 { break 'blocks; }
                if pa >= RAM_WINDOW_END {
                    use crate::bus::{IOP_RAM_EE, IOP_RAM_EE_END};
                    if spr { break 'blocks; }
                    // ROM and the lent IOP window are stable for the lifetime
                    // of a native call. Never map a write to firmware.
                    let address = match pa {
                        ROM_BASE..=0x1fff_ffff if !m.store => {
                            let off = (pa - ROM_BASE) as usize;
                            if off + m.span as usize > b.rom.len() { break 'blocks; }
                            b.rom.as_ptr().wrapping_add(off).cast_mut()
                        }
                        IOP_RAM_EE..IOP_RAM_EE_END if iop_bank.1 != 0 => {
                            let off = pa as usize & (iop_bank.1-1);
                            if off + m.span as usize > iop_bank.1 { break 'blocks; }
                            iop_bank.0.wrapping_add(off)
                        }
                        // A single, side-effect-free status read can be
                        // sampled once per block. The next sync rechecks it.
                        _ if !m.store && !block.linked && block.access.len()==1
                            && m.span == m.size as u16 && b.trace.is_none() => {
                            status_word = match (pa,m.size) {
                                (0x1200_0000..=0x1200_1fff, 1|2|4|8) =>
                                    b.gs.priv_read((pa - 0x1200_0000) & !7) >> (8*(pa & 7)),
                                (0x1000_0000..=0x1000_1fff | 0x1000_3000..=0x1000_3fff |
                                 0x1000_8000..=0x1000_e0ff | 0x1000_f200..=0x1000_f2ff |
                                 crate::intc::I_STAT | crate::intc::I_MASK, 1|2|4) =>
                                    (b.hw_read32(pa) >> (8*(pa & 3))) as u64,
                                _ => break 'blocks,
                            };
                            std::ptr::from_mut(&mut status_word).cast()
                        }
                        _ => break 'blocks,
                    };
                    if block.access.len()==1 { direct = address; } else { dst.write(address); }
                    continue;
                }
                let offset = pa & RAM_MASK;
                // A write into the code page could replace a later instruction.
                if !spr && m.store && a < RAM_WINDOW_END && offset >> 12 == (a & RAM_MASK) >> 12 {
                    break 'blocks;
                }
                // Prevalidate both memory banks independently. No buffer
                // can move between preflight and the native call.
                let bank = if spr { spr_bank } else { ram };
                if offset as usize + m.span as usize > bank.1 { break 'blocks; }
                let address = bank.0.wrapping_add(offset as usize);
                if block.access.len()==1 { direct = address; } else { dst.write(address); }
            }
            // Win64 ABI on both hosts: RCX=GPR, RDX=zero, R8=direct base or validated address list, R9D=iterations.
            // Stack arguments are FPRs and VU0 vectors.
            let loops = if block.repeat && block.loop_base.is_none_or(|(r,v)| cpu.gpr32(r) == v) {
                budget / count
            } else { 1 };
            type Code = unsafe extern "win64" fn(*mut u128, usize, *const *mut u8, u32, *mut u32, *mut [u32; 4], *mut u32, *mut u32, *mut u128, *mut u128,u32) -> u64;
            let packed = if count == 0 {
                // Vector-only blocks start immediately at the current PC.
                pc as u64
            } else {
                unsafe {
                    let Some(ptr) = self.arena.address(block.code.as_ref().unwrap()) else { break 'blocks };
                    let mut cp0=0;
                    if let Some((at,op))=block.timed {
                        let elapsed=ran_total+stalls+at;
                        match op {
                            Timed::Multiply{pipe,write}=>{
                                if !cpu.reserve_hilo(pipe,elapsed,write) {break 'blocks;}
                            }
                            Timed::Cop0{rd,word}=>{
                                let Some(v)=cpu.native_cp0(rd,word,elapsed) else {break 'blocks};
                                cp0=v;
                            }
                        }
                    }
                    let call: Code = std::mem::transmute(ptr);
                    call(
                        cpu.r.gpr.as_mut_ptr(),
                        0,
                        if block.access.len()==1 { direct.cast() } else { offsets.as_ptr().cast() },
                        loops,
                        cpu.r.fpr.as_mut_ptr(),
                        b.vu0.vf.as_mut_ptr(),
                        &mut cpu.r.acc,
                        &mut cpu.r.fcr31,
                        &mut cpu.r.hi,&mut cpu.r.lo,cp0,
                    )
                }
            };
            // Bit 63 signals a nullified branch-likely delay slot.
            let remaining = (packed >> 32) as u32;
            let completed = (loops - (remaining & 0xffff)) * count;
            // The taken edge of a linked conditional retires just the
            // prefix and delay slot. Its target uses the same event budget
            // and the usual fetch, register and memory guards.
            let ran = if remaining & 0x4000_0000 != 0 {
                completed + ((remaining >> 16) & 0xff) - 1
            } else {
                completed - (remaining >> 31)
            };
            pc = packed as u32;
            ran_total += ran;
            budget -= ran;
            // A straight-line block can end in a run of dependent VU macros.
            // Issue one at a time up to the exact event horizon, including
            // the last instruction's pipeline stall just like step_until.
            if !block.upper.is_empty() {
                let now = cpu.cycles + (ran_total + stalls) as u64;
                b.vu0.cycle = b.vu0.cycle.max(now);
                let (issued,cost)=b.vu0.issue_run(&block.upper,budget);
                stalls += cost-issued;
                ran_total += issued;
                pc = pc.wrapping_add(4*issued);
                budget = budget.saturating_sub(cost);
                if budget == 0 {
                    b.now = cpu.cycles + (ran_total + stalls) as u64 - 1;
                    cpu.retire_timed_block(ran_total, ran_total + stalls, pc);
                    return true;
                }
            }
            // The built-in kernel permits chaining up to its poll deadline,
            // except on entry to a kernel service or exception vector.
            if budget < 2 || (b.hle.is_some() && pc & 0xffff_e000 == 0x8000_0000) {
                break;
            }
        }
        if ran_total == 0 {
            return false;
        }
        b.now = cpu.cycles + (ran_total + stalls) as u64 - 1;
        cpu.retire_timed_block(ran_total, ran_total + stalls, pc);
        cpu.cycles >= end || b.kick || budget < 2
    }
}
// RealIop derives Default. EE construction always requests its own pool.
impl Default for Cache {
    fn default() -> Self {
        Self::session(&IOP)
    }
}
impl Clone for Cache {
    fn clone(&self) -> Self {
        Self::new()
    }
}
impl Cache {
    pub(crate) fn iop_run(
        &mut self,
        cpu: &mut aruanps2_iop::Iop,
        ram: &mut [u8],
        rom: &[u8],
        until: u64,
    ) -> bool {
        use aruanps2_iop::*;
        let pc = cpu.pc;
        let sr = cpu.cop0[COP0_SR];
        if !self.enabled
            || cpu.in_delay
            || cpu.load_reg != 0
            || pc & 3 != 0
            || cpu.next_pc != pc.wrapping_add(4)
            || (sr & SR_KUC != 0 && pc >= 0x80000000)
            || (sr & SR_IEC != 0 && sr & cpu.cop0[COP0_CAUSE] & SR_IM != 0)
            || until <= cpu.cycles + 1
        {
            return false;
        }
        let slot = self.slot(pc);
        let e = &mut self.entries[slot];
        if e.hot < 32 {
            e.hot += 1;
            return false;
        }
        if e.hot == 255 {
            return false;
        }
        let addr = phys(pc);
        let len = ((4096 - (pc & 4095)) as usize).min(MAX * 4);
        let bytes = if addr < crate::iop_bus::IOP_RAM_WINDOW {
            let i = addr as usize & (crate::iop_bus::IOP_RAM_SIZE - 1);
            ram.get(i..i + len)
        } else if (ROM_BASE..=0x1fff_ffff).contains(&addr) {
            let i = (addr - ROM_BASE) as usize;
            rom.get(i..i + len)
        } else {
            None
        };
        let Some(bytes) = bytes else { return false };
        if e.block.is_none() {
            e.block = measured(&mut self.stats,&mut self.arena,pc, bytes, true).map(Box::new);
            if e.block.is_none() {
                e.hot = 255;
                return false;
            }
        }
        let block = e.block.as_ref().unwrap();
        if !bytes.starts_with(&block.words) {
            *e = Entry::default();
            return false;
        }
        let count = (block.words.len() / 4) as u64;
        let budget = until - cpu.cycles;
        if budget < count {
            return false;
        }
        let loops = if block.repeat {
            (budget / count).min(65535) as u32
        } else {
            1
        };
        // Preflight every RAM access before issuing any instruction.
        // Leave cache isolation, MMIO and address faults to the interpreter.
        let mut offsets = [0u32; MAX];
        for (off, m) in offsets.iter_mut().zip(&block.access) {
            let va = cpu.gpr[m.base as usize].wrapping_add(m.offset);
            let pa = phys(va);
            if sr & SR_ISC != 0 || (sr & SR_KUC != 0 && va >= 0x80000000)
                || pa >= crate::iop_bus::IOP_RAM_WINDOW || pa & (m.size as u32 - 1) != 0 {
                return false;
            }
            let mask = crate::iop_bus::IOP_RAM_SIZE as u32 - 1;
            *off = pa & mask;
            if *off as usize + m.size as usize > ram.len()
                || (m.store && addr < crate::iop_bus::IOP_RAM_WINDOW
                    && *off >> 12 == (addr & mask) >> 12) {
                return false;
            }
        }
        type Code = unsafe extern "win64" fn(*mut u32, *mut u8, *const u32, u32, *mut u32) -> u64;
        let packed = unsafe {
            let Some(ptr) = self.arena.address(block.code.as_ref().unwrap()) else { return false };
            let call: Code = std::mem::transmute(ptr);
            call(cpu.gpr.as_mut_ptr(), ram.as_mut_ptr(), offsets.as_ptr(), loops, &mut cpu.load_val)
        };
        cpu.cop0[COP0_CAUSE] &= !CAUSE_IP2;
        cpu.cycles += (loops - (packed >> 32) as u32) as u64 * count;
        cpu.jump_to(packed as u32);
        true
    }
}
fn likely(op: Op) -> bool {
    use Op::*;
    matches!(op, Bc1tl | Bc1fl | Beql | Bnel | Blezl | Bgtzl | Bltzl | Bgezl)
}
fn arithmetic(op: Op) -> bool {
    use Op::*;
    matches!(op, AddS | SubS | MulS | AddaS | SubaS | MulaS |
        MaddS | MsubS | MaddaS | MsubaS | MinS | MaxS | CvtWS | CvtSW | CF | CEq | CLt | CLe)
}

// The EE's exponent range and rounding differ from IEEE single precision.
// Share the VU's exact math while keeping the register file in the block.
unsafe extern "win64" fn scalar(fpr: *mut u32, acc: *mut u32, flags: *mut u32, raw: u32) {
    use aruanps2_ee::fcr;
    use aruanps2_vu::float;
    // SAFETY: the block receives all 32 lanes and distinct ACC/FCR pointers.
    unsafe {
        let a = *fpr.add(((raw >> 11) & 31) as usize);
        let b = *fpr.add(((raw >> 16) & 31) as usize);
        let d = fpr.add(((raw >> 6) & 31) as usize);
        let op = raw & 63;
        let result = match op {
            0 | 24 => float::add(a, b),
            1 | 25 => float::sub(a, b),
            2 | 26 => float::mul(a, b),
            28 | 30 => float::madd(*acc, a, b),
            29 | 31 => float::msub(*acc, a, b),
            32 => { *d = float::itof(a, 0); return; }
            36 => { *d = float::ftoi(a, 0); return; }
            40 => { *d = float::max(a, b); return; }
            41 => { *d = float::min(a, b); return; }
            48 | 50 | 52 | 54 => {
                let key = |x: u32| {
                    let mag = (x & 0x7fff_ffff) as i32;
                    if float::is_zero(x) { 0 } else if x >> 31 != 0 { -mag } else { mag }
                };
                let (x, y) = (key(a), key(b));
                let yes = match op { 50 => x == y, 52 => x < y, 54 => x <= y, _ => false };
                *flags = (*flags & !fcr::C) | if yes { fcr::C } else { 0 };
                return;
            }
            _ => unreachable!(),
        };
        *flags &= !(fcr::O | fcr::U);
        if result.o { *flags |= fcr::O | fcr::SO; }
        if result.u { *flags |= fcr::U | fcr::SU; }
        if matches!(op, 24..=26 | 30 | 31) { *acc = result.v; } else { *d = result.v; }
    }
}

fn uses_fpu(op: Op) -> bool {
    use Op::*;
    arithmetic(op) || matches!(op, Bc1f | Bc1fl | Bc1t | Bc1tl | Lwc1 | Swc1 | Mfc1 | Mtc1 | MovS | AbsS | NegS)
}
fn branch(op: Op) -> bool {
    use Op::*;
    likely(op) || matches!(op, Bc1f | Bc1t | Beq | Bne | Blez | Bgtz | Bltz | Bgez | J | Jal | Jr | Jalr)
}
fn memory(op: Op) -> Option<(u32, bool)> {
    use Op::*;
    Some(match op {
        Lb | Lbu => (1, false),
        Lh | Lhu => (2, false),
        Lw | Lwu | Lwc1 => (4, false),
        Ld => (8, false),
        Lq | Lqc2 => (16, false),
        Sb => (1, true),
        Sh => (2, true),
        Sw | Swc1 => (4, true),
        Sd => (8, true),
        Sq | Sqc2 => (16, true),
        _ => return None,
    })
}
fn packed(op: Op) -> bool {
    use Op::*;
    matches!(op, Por | Pand | Pxor | Pnor
        | Paddw | Psubw | Paddh | Psubh | Paddb | Psubb | Paddsh | Psubsh | Paddsb
        | Psubsb | Padduh | Psubuh | Paddub | Psubub | Pcgtw | Pcgth | Pcgtb | Pceqw
        | Pceqh | Pceqb | Pmaxh | Pminh | Pextlb | Pextlh | Pextlw | Pextub | Pextuh | Pextuw
        | Psllh | Psrlh | Psrah | Psllw | Psrlw | Psraw
        | Pcpyh | Pexeh | Prevh | Pexch | Pexew | Pexcw | Prot3w
        | Pcpyld | Pcpyud) || (matches!(op, Pmaxw | Pminw) && std::is_x86_feature_detected!("sse4.1"))
}

fn trapping(op: Op) -> bool {
    use Op::*;
    matches!(op, Addi | Daddi | Add | Dadd | Sub | Dsub)
}

fn dest(i: Inst) -> Option<u8> {
    use Op::*;
    Some(match i.op {
        Sync | Pref | Lwc1 | Mtc1 | Lqc2 => 0,
        Qmtc2 => 0,
        Qmfc2 => i.rt,
        Mfc1 => i.rt,
        op if uses_fpu(op) => 0,
        op if packed(op) => i.rd,
        Add | Dadd | Sub | Dsub => i.rd,
        Addi | Daddi => i.rt,
        Movz | Movn | Dsll | Dsrl | Dsra | Dsll32 | Dsrl32 | Dsra32
        | Sllv | Srlv | Srav | Dsllv | Dsrlv | Dsrav
        | Sll | Srl | Sra | Addu | Subu | Daddu | Dsubu | And | Or | Xor | Nor | Slt | Sltu => i.rd,
        Addiu | Daddiu | Andi | Ori | Xori | Lui | Slti | Sltiu => i.rt,
        Jal => 31,
        Jalr => i.rd,
        op if branch(op) => 0,
        op => {
            if memory(op)?.1 {
                0
            } else {
                i.rt
            }
        }
    })
}
fn measured(stats: &mut Option<Stats>, arena: &mut Arena, pc: u32, bytes: &[u8], iop: bool) -> Option<Block> {
    let Some(s) = stats else { return compile(arena,pc,bytes,iop) };
    let start = std::time::Instant::now();
    let result = compile(arena,pc,bytes,iop);
    s.elapsed += start.elapsed();
    s.compiled += result.is_some() as u64;
    result
}
fn compile(arena: &mut Arena, pc: u32, bytes: &[u8], iop: bool) -> Option<Block> {
    let mut timed=None;
    let mut ops: Vec<Inst> = Vec::new();
    let mut access = Vec::new();
    // Express each known address as an entry GPR plus a wrapping offset.
    // This lets stack adjustments and pointer bumps stay in the block.
    let mut bases: [Option<(usize, u32)>;32] = std::array::from_fn(|r| Some((r, 0)));
    let mut written = 0u32;
    let mut has_branch = false;
    let mut after_store = false;
    let mut link = None;
    for chunk in bytes.chunks_exact(4) {
        let i = decode(u32::from_le_bytes(chunk.try_into().ok()?));
        // A timed instruction must issue unconditionally. Keep a single
        // reservation per block and never speculate past a trapping op.
        let special = match i.op {
            Op::Mfc0 if i.rd as usize!=aruanps2_ee::reg::RANDOM =>
                Some(Timed::Cop0{rd:i.rd as usize,word:i.raw}),
            Op::Mult|Op::Multu|Op::Mult1|Op::Multu1|Op::Mfhi|Op::Mfhi1|Op::Mflo|Op::Mflo1 =>
                Some(Timed::Multiply {
                    pipe:matches!(i.op,Op::Mult1|Op::Multu1|Op::Mfhi1|Op::Mflo1) as usize,
                    write:matches!(i.op,Op::Mult|Op::Mult1|Op::Multu|Op::Multu1),
                }),
            _=>None,
        };
        let d = if let Some(t)=special {
            if iop || has_branch || link.is_some() || timed.is_some()
                || ops.iter().any(|o|trapping(o.op)) {break;}
            timed=Some((ops.len() as u32,t));
            if i.op==Op::Mfc0 {i.rt} else {i.rd}
        } else if let Some(d)=dest(i) {d} else {break};
        // The fallthrough can use guarded RAM. A failed guard retries
        // from the head with no guest effects. Never speculate MMIO.
        if link.is_some() && (uses_fpu(i.op) ||
            matches!(i.op,Op::Qmtc2|Op::Qmfc2) || trapping(i.op)) { break; }
        // Only admit an IOP load with an exception-free, non-branch delay
        // instruction. Both execute in the same validated block. No load
        // may be pending at either end of a block.
        if iop && matches!(i.op, Op::Lb | Op::Lbu | Op::Lh | Op::Lhu | Op::Lw) {
            if has_branch { break; }
            let pos = (ops.len() + 1) * 4;
            let Some(word) = bytes.get(pos..pos+4) else { break };
            let next = decode(u32::from_le_bytes(word.try_into().ok()?));
            if !matches!(next.op,
                Op::Addu | Op::Subu | Op::Addiu | Op::And | Op::Or | Op::Xor | Op::Nor |
                Op::Sll | Op::Srl | Op::Sra | Op::Andi | Op::Ori | Op::Xori | Op::Lui) {
                break;
            }
            after_store = false;
        }
        if iop && (i.op == Op::Jalr || packed(i.op) || trapping(i.op)
            || matches!(i.op, Op::Lwu | Op::Ld | Op::Lq | Op::Sd | Op::Sq | Op::Lqc2 | Op::Sqc2)
            || likely(i.op) || uses_fpu(i.op) || matches!(i.op,
            Op::Qmtc2 | Op::Qmfc2 |
            Op::Daddu | Op::Dsubu | Op::Daddiu | Op::Movz | Op::Movn | Op::Sync | Op::Pref
            | Op::Dsll | Op::Dsrl | Op::Dsra | Op::Dsll32 | Op::Dsrl32 | Op::Dsra32
            | Op::Dsllv | Op::Dsrlv | Op::Dsrav)) {
            break;
        }
        if has_branch && (branch(i.op) || trapping(i.op)) {
            break;
        }
        // Stores cannot alias this code page. Keep the arithmetic and
        // return branch of a store sequence together, but stop at padding.
        if after_store && !has_branch && i.raw == 0 {
            break;
        }
        let mut store = false;
        if let Some((size, w)) = memory(i.op) {
            // Fold a constant high half into the preflight address. The
            // actual LUI still executes, even if the load uses the same GPR.
            let Some((base, delta)) = bases[i.rs as usize] else { break };
            let offset = delta.wrapping_add(i.imm);
            access.push(Access {
                base: base as u8,
                offset,
                size: size as u8,
                span: size as u16,
                store: w,
            });
            store = w;
        }
        if d != 0 {
            bases[d as usize] = match i.op {
                Op::Lui => Some((0, i.imm << 16)),
                Op::Addiu | Op::Daddiu | Op::Addi | Op::Daddi =>
                    bases[i.rs as usize].map(|(r,v)| (r,v.wrapping_add(i.imm))),
                Op::Addu | Op::Daddu | Op::Or if i.rt == 0 => bases[i.rs as usize],
                Op::Addu | Op::Daddu | Op::Or if i.rs == 0 => bases[i.rt as usize],
                Op::Ori if matches!(bases[i.rs as usize], Some((0,_))) =>
                    bases[i.rs as usize].map(|(_,v)| (0,v | (i.imm & 65535))),
                _ => None,
            };
            written |= 1 << d
        }
        ops.push(i);
        after_store |= store;
        // Link the fallthrough of a forward conditional branch directly
        // into the same allocation. Both sides share a code-page guard.
        // Leave backward edges to the polling-loop emitter.
        if has_branch && !iop && link.is_none() && ops.len() <= 12 && pc & 0xffff_e000 != 0x8000_0000 {
            let br = ops[ops.len()-2];
            if matches!(br.op, Op::Beq | Op::Bne | Op::Blez | Op::Bgtz | Op::Bltz | Op::Bgez)
                && (1..=0x7fff).contains(&br.imm) && !(br.op == Op::Beq && br.rs == br.rt)
                && bytes.len() >= (ops.len()+2)*4 {
                link = Some(ops.len());
                has_branch = false;
                continue;
            }
        }
        if has_branch || (after_store && ops.len() >= 12 && !branch(i.op)) {
            break;
        }
        has_branch = branch(i.op);
    }
    if ops.last().is_some_and(|i| branch(i.op)) {
        ops.pop();
        has_branch = false
    }
    if link == Some(ops.len()) {
        link = None;
        has_branch = true;
    }
    let mut upper = Vec::new();
    if !iop && link.is_none() && !has_branch && !ops.iter().any(|i| trapping(i.op)) {
        for word in bytes[ops.len()*4..].chunks_exact(4) {
            let raw = u32::from_le_bytes(word.try_into().ok()?);
            let Some(op) = aruanps2_vu::decode_macro(raw) else { break };
            upper.push(op);
        }
    }
    if ops.len()<2 && upper.is_empty() {
        return None;
    }
    if ops.is_empty() {
        return Some(Block {
            timed:None,
            prefixes: Vec::new(),
            interlock: true,
            vu: true,
            fpu: false,
            fpu_dependencies: 0,
            code: None,
            words: bytes[..upper.len() * 4].to_vec(),
            upper,
            access,
            repeat: false,
            linked:false,
            loop_base: None,
        });
    }
    // A branch delay slot may reload the high half of the polling
    // address. Reuse the preflight address only if it is already equal
    // on entry. The first iteration can still take a different address.
    let loop_base = if !iop && has_branch && access.len() == 1 {
        ops.last().filter(|i| i.op == Op::Lui && i.rt != 0
            && i.rt == access[0].base)
            .map(|i| (i.rt as usize, i.imm << 16))
    } else { None };
    // Only a back edge to this exact PC can use the native loop
    // counter. Avoid budget division and a redundant target comparison
    // for returns, forward branches and calls to other functions.
    let backedge = has_branch && {
        let br=ops[ops.len()-2];
        let base=pc.wrapping_add((ops.len() as u32-1)*4);
        match br.op {
            Op::Jr | Op::Jalr => false,
            Op::J | Op::Jal => ((base & 0xf0000000) | (br.imm<<2)) == pc,
            _ => base.wrapping_add(br.imm<<2)==pc,
        }
    };
    let repeat = timed.is_none() && link.is_none() && backedge && access.iter().all(|m|
        !m.store && (written & (1 << m.base) == 0 || loop_base.is_some()));
    // A single host base register can cover a whole stack save/restore,
    // vector stream or struct. Use one translation and a page guard. A
    // cross-page group retries in the interpreter, never across banks.
    let mut displacements = [0i32; MAX];
    if !iop && access.len() > 1 {
        let first = &access[0];
        let size = first.size as u32;
        let lo = access.iter().map(|m| m.offset as i32).min()?;
        let hi = access.iter().map(|m| m.offset as i32).max()?;
        if hi.abs_diff(lo) < 4096 && access.iter().all(|m| m.base == first.base
            && m.size == first.size && (m.offset.wrapping_sub(lo as u32) & (size-1)) == 0) {
            for (dst,m) in displacements.iter_mut().zip(&access) {
                *dst = (m.offset as i32)-lo;
            }
            let store = access.iter().any(|m| m.store);
            access.truncate(1);
            access[0].offset = lo as u32;
            access[0].span = (hi-lo) as u16 + size as u16;
            access[0].store = store;
        }
    }
    let mut a = VecAssembler::<X64Relocation>::new(0);
    let mut slot = 0i32;
    // RAX retains the last scalar write-through result until an emitter
    // consumes it. Every exit still has a fully materialized register file.
    let mut delayed = None;
    let mut dependent_load = false;
    let mut cached = None;
    let mut allocated_until = 0;
    let mut fp_regs = [None;3];
    dynasm!(a; .arch x64; start:);
    // Collapse ADDIU counter,-1 / BNE counter,zero / NOP. R9 holds
    // complete iterations before the nearest device or timer event.
    // A zero input wraps to -1, so it cannot exit in this slice.
    if !iop && repeat && ops.len()==3 && ops[0].op==Op::Addiu
        && ops[0].rs!=0 && ops[0].rs==ops[0].rt && ops[0].imm==u32::MAX
        && ops[1].op==Op::Bne && ops[1].rs==ops[0].rt && ops[1].rt==0
        && ops[2].raw==0 {
        let reg=16*ops[0].rt as i32;
        let exit=pc.wrapping_add(12) as i32;
        dynasm!(a; mov eax,[rcx+reg]; mov edx,r9d; cmp eax,edx; cmovb edx,eax
            ; test eax,eax; cmovz edx,r9d; sub r9d,edx; sub eax,edx
            ; movsxd rax,eax; mov [rcx+reg],rax; mov eax,pc as i32
            ; mov edx,exit; cmovz eax,edx; shl r9,32; or rax,r9; ret);
    }
    for (n, i) in ops.iter().enumerate() {
        use Op::*;
        if let Some((at,reg)) = delayed {
            if n == at {
                dynasm!(a;movd DWORD [rcx+reg],xmm2);
                delayed = None;
            }
        }
        if link == Some(n) {
            let next = pc.wrapping_add(n as u32 * 4) as i32;
            // Exit before the successor if the branch was taken. Keep the
            // delay slot and account only the instructions actually issued.
            let prefix = ((n as i32 + 1) << 16) | 0x4000_0000;
            dynasm!(a;cmp r10d,next;je >linked;or r9d,prefix;shl r9,32
                ;mov eax,r10d;or rax,r9;ret;linked:);
        }
        if n < allocated_until { continue; }
        // XMM3..5 hold live FPRs, XMM0..2 are the arithmetic inputs.
        // Every external call and non-FMAC operation terminates the range.
        if !arithmetic(i.op) { fp_regs.fill(None); }
        if !iop && (n==0 || !branch(ops[n-1].op)) {
            let count = alloc::emit(&mut a,&ops[n..],access.len()==1,&mut slot,&displacements);
            if count != 0 {
                allocated_until = n+count;
                cached = None;
                continue;
            }
        }
        // A no-op still retires, but does not clobber the forwarded value.
        if i.raw == 0 { continue; }
        let previous = cached.take();
        let stride = if iop { 4 } else { 16 };
        let s = i.rs as i32 * stride;
        let t = i.rt as i32 * stride;
        if let Some((at,special))=timed && at==n as u32 {
            let dst=i.rd as i32*16;
            match special {
                Timed::Cop0{..}=>{
                    if t!=0 {dynasm!(a; movsxd rax,DWORD [rsp+88]; mov [rcx+t],rax);}
                }
                Timed::Multiply{pipe,write}=>{
                    let off=pipe as i32*8;
                    if write {
                        dynasm!(a; mov eax,[rcx+s]);
                        if matches!(i.op,Mult|Mult1) {dynasm!(a; imul DWORD [rcx+t]);}
                        else {dynasm!(a; mul DWORD [rcx+t]);}
                        dynasm!(a; movsxd rax,eax; movsxd rdx,edx
                            ; mov r11,[rsp+72]; mov [r11+off],rdx
                            ; mov r11,[rsp+80]; mov [r11+off],rax; xor edx,edx);
                    } else {
                        let arg=if matches!(i.op,Mfhi|Mfhi1) {72} else {80};
                        dynasm!(a; mov r11,[rsp+arg]; mov rax,[r11+off]);
                    }
                    if dst!=0 {dynasm!(a; mov [rcx+dst],rax);}
                }
            }
            continue;
        }
        let d = dest(*i)? as i32 * stride;
        let imm = i.imm as i32;
        let z = imm & 65535;
        let shift = i.sa as i8;
        let here = pc.wrapping_add(n as u32 * 4);
        if branch(i.op) {
            let fall = here.wrapping_add(8) as i32;
            let target = here.wrapping_add(4).wrapping_add(i.imm << 2) as i32;
            if iop {
                dynasm!(a;mov r10d,fall;mov r11d,target;mov eax,[rcx+s]);
                match i.op {
                    Beq => dynasm!(a;cmp eax,[rcx+t];cmove r10d,r11d),
                    Bne => dynasm!(a;cmp eax,[rcx+t];cmovne r10d,r11d),
                    Blez => dynasm!(a;test eax,eax;cmovle r10d,r11d),
                    Bgtz => dynasm!(a;test eax,eax;cmovg r10d,r11d),
                    Bltz => dynasm!(a;test eax,eax;cmovl r10d,r11d),
                    Bgez => dynasm!(a;test eax,eax;cmovge r10d,r11d),
                    Jr => dynasm!(a;mov r10d,eax),
                    J | Jal => {
                        let addr = ((here.wrapping_add(4) & 0xf0000000) | (i.imm << 2)) as i32;
                        dynasm!(a;mov r10d,addr);
                        if i.op == Jal {
                            dynasm!(a;mov DWORD [rcx+124],fall)
                        }
                    }
                    _ => return None,
                }
                continue;
            }
            if matches!(i.op, Bc1f | Bc1t | Bc1fl | Bc1tl) {
                let bit = aruanps2_ee::fcr::C as i32;
                dynasm!(a;mov r10d,fall;mov r11d,target;mov rax,[rsp+64];test DWORD [rax],bit);
                match i.op {
                    Bc1f => dynasm!(a;cmovz r10d,r11d),
                    Bc1t => dynasm!(a;cmovnz r10d,r11d),
                    Bc1fl => dynasm!(a;jnz >annul;mov r10d,r11d),
                    _ => dynasm!(a;jz >annul;mov r10d,r11d),
                }
                continue;
            }
            dynasm!(a;mov r10d,fall;mov r11d,target);
            if previous != Some(s) && !matches!(i.op, J | Jal) {
                if s == 0 { dynasm!(a;xor eax,eax); }
                else { dynasm!(a;mov rax,[rcx+s]); }
            }
            if likely(i.op) {
                // Branch condition selects whether to execute the delay instruction.
                match i.op {
                    Beql => dynasm!(a;cmp rax,[rcx+t];jne >annul),
                    Bnel => dynasm!(a;cmp rax,[rcx+t];je >annul),
                    Blezl => dynasm!(a;test rax,rax;jg >annul),
                    Bgtzl => dynasm!(a;test rax,rax;jle >annul),
                    Bltzl => dynasm!(a;test rax,rax;jge >annul),
                    Bgezl => dynasm!(a;test rax,rax;jl >annul),
                    _ => return None,
                }
                dynasm!(a;mov r10d,r11d);
                continue;
            }
            match i.op {
                Beq if t == 0 => dynasm!(a;test rax,rax;cmove r10d,r11d),
                Bne if t == 0 => dynasm!(a;test rax,rax;cmovne r10d,r11d),
                Beq => dynasm!(a;cmp rax,[rcx+t];cmove r10d,r11d),
                Bne => dynasm!(a;cmp rax,[rcx+t];cmovne r10d,r11d),
                Blez => dynasm!(a;test rax,rax;cmovle r10d,r11d),
                Bgtz => dynasm!(a;test rax,rax;cmovg r10d,r11d),
                Bltz => dynasm!(a;test rax,rax;cmovl r10d,r11d),
                Bgez => dynasm!(a;test rax,rax;cmovge r10d,r11d),
                Jr => dynasm!(a;mov r10d,eax),
                Jalr => {
                    dynasm!(a;mov r10d,eax);
                    if d != 0 { dynasm!(a;mov rax,QWORD fall as i64;mov [rcx+d],rax); }
                }
                J | Jal => {
                    let addr = ((here.wrapping_add(4) & 0xf0000000) | (i.imm << 2)) as i32;
                    dynasm!(a;mov r10d,addr);
                    if i.op == Jal {
                        dynasm!(a;mov rax,QWORD fall as i64;mov [rcx+496],rax)
                    }
                }
                _ => return None,
            }
            continue;
        }
        if memory(i.op).is_some() {
            if iop {
                dynasm!(a;mov r11d,[r8+slot]);
                slot += 4;
            } else {
                if access.len()==1 {
                    let disp = displacements[slot as usize/8];
                    dynasm!(a;lea r11,[r8+disp]);
                } else {
                    dynasm!(a;mov r11,[r8+slot]);
                }
                slot += 8;
            }
            match i.op {
                Lqc2 => {
                    let vf = i.rt as i32 * 16;
                    if vf != 0 {
                        dynasm!(a;movdqu xmm0,[rdx+r11];mov rax,[rsp+48];movdqu [rax+vf],xmm0);
                    }
                    continue;
                }
                Sqc2 => {
                    let vf = i.rt as i32 * 16;
                    dynasm!(a;mov rax,[rsp+48];movdqu xmm0,[rax+vf];movdqu [rdx+r11],xmm0);
                    continue;
                }
                Lwc1 => {
                    let ft = i.rt as i32 * 4;
                    dynasm!(a;mov eax,[rdx+r11];mov r11,[rsp+40];mov [r11+ft],eax);
                    continue;
                }
                Swc1 => {
                    let ft = i.rt as i32 * 4;
                    dynasm!(a;mov rax,[rsp+40];mov eax,[rax+ft];mov [rdx+r11],eax);
                    continue;
                }
                Lq => {
                    if d != 0 {
                        dynasm!(a;movdqu xmm0,[rdx+r11];movdqu [rcx+d],xmm0);
                    }
                    continue;
                }
                Sq => {
                    dynasm!(a;movdqu xmm0,[rcx+t];movdqu [rdx+r11],xmm0);
                    continue;
                }
                Lb => dynasm!(a;movsx rax,BYTE [rdx+r11]),
                Lbu => dynasm!(a;movzx eax,BYTE [rdx+r11]),
                Lh => dynasm!(a;movsx rax,WORD [rdx+r11]),
                Lhu => dynasm!(a;movzx eax,WORD [rdx+r11]),
                Lw => dynasm!(a;movsxd rax,DWORD [rdx+r11]),
                Lwu => dynasm!(a;mov eax,[rdx+r11]),
                Ld => dynasm!(a;mov rax,[rdx+r11]),
                Sb => dynasm!(a;mov eax,[rcx+t];mov [rdx+r11],al),
                Sh => dynasm!(a;mov eax,[rcx+t];mov [rdx+r11],ax),
                Sw => dynasm!(a;mov eax,[rcx+t];mov [rdx+r11],eax),
                Sd => dynasm!(a;mov rax,[rcx+t];mov [rdx+r11],rax),
                _ => return None,
            }
        } else {
            // The fifth win64 argument follows the return address and shadow space.
            let foff = i.rd as i32 * 4;
            let fd = i.sa as i32 * 4;
            if arithmetic(i.op) {
                let op = i.raw & 63;
                let fast = std::is_x86_feature_detected!("avx512f")
                    && matches!(op,0..=2 | 24..=26 | 28..=31);
                if fast {
                    // With normal inputs in this interval both the product
                    // and a cancellation result remain normal or exactly
                    // zero. Use EVEX per-operation rounding, never MXCSR.
                    dynasm!(a;mov r11,[rsp+40]);
                    for (k,r) in [i.rd,i.rt].into_iter().enumerate() {
                        let x=k as u8;
                        let at=r as i32*4;
                        if let Some(j) = fp_regs.iter().position(|v| *v==Some(r)) {
                            let host=j as u8+3;
                            dynasm!(a;movaps Rx(x),Rx(host));
                        } else {
                            dynasm!(a;movd Rx(x),DWORD [r11+at]);
                        }
                        dynasm!(a;movd eax,Rx(x);and eax,0x7fff_ffff;jz >valid
                            ;sub eax,80<<23;cmp eax,96<<23;jae >slow_fp;valid:);
                    }
                    if op>=28 {
                        dynasm!(a;mov rax,[rsp+56];movd xmm2,DWORD [rax];movd eax,xmm2
                            ;and eax,0x7fff_ffff;jz >valid;sub eax,80<<23
                            ;cmp eax,96<<23;jae >slow_fp;valid:);
                    }
                    // VADDSS/VSUBSS/VMULSS xmm0,xmm0,xmm1,{rz-sae}.
                    // Two instructions for MADD/MSUB preserve the EE's
                    // separately truncated product.
                    let opcode = match op { 0|24=>0x58,1|25=>0x5c,_=>0x59 };
                    a.extend([0x62u8,0xf1,0x7e,0x78,opcode,0xc1]);
                    if op>=28 {
                        a.extend([0x62u8,0xf1,0x6e,0x78,if op&1==0 {0x58} else {0x5c},0xc0]);
                    }
                    let clear = !(aruanps2_ee::fcr::O|aruanps2_ee::fcr::U) as i32;
                    dynasm!(a;mov rax,[rsp+64];and DWORD [rax],clear);
                    if matches!(op,24..=26|30|31) {
                        dynasm!(a;mov rax,[rsp+56];movd DWORD [rax],xmm0);
                    } else {
                        dynasm!(a;movd DWORD [r11+fd],xmm0);
                        // Keep a result if read again before the next
                        // barrier. Evict the value used farthest ahead.
                        let future = |reg:u8| {
                            for (pos,next) in ops[n+1..].iter().enumerate() {
                                if !arithmetic(next.op) { break; }
                                if next.rd==reg || next.rt==reg { return pos; }
                                if next.sa==reg { break; }
                            }
                            usize::MAX
                        };
                        for v in &mut fp_regs {
                            if *v==Some(i.sa) { *v=None; }
                        }
                        if future(i.sa)!=usize::MAX {
                            let j = (0..3).max_by_key(|&j| fp_regs[j].map_or(usize::MAX,future)).unwrap();
                            fp_regs[j]=Some(i.sa);
                            let host=j as u8+3;
                            dynasm!(a;movaps Rx(host),xmm0);
                        }
                    }
                    dynasm!(a;jmp >after_fp;slow_fp:);
                } else { fp_regs.fill(None); }
                // Preserve base pointers, remaining budget and branch target.
                // Five pushes align the Win64 call and leave 32 bytes of home space.
                let addr = scalar as *const () as i64;
                dynasm!(a;push rcx;push rdx;push r8;push r9;push r10;sub rsp,32
                    ;mov rcx,[rsp+112];mov rdx,[rsp+128];mov r8,[rsp+136]
                    ;mov r9d,i.raw as i32;mov rax,QWORD addr;call rax
                    ;add rsp,32;pop r10;pop r9;pop r8;pop rdx;pop rcx);
                if fast {
                    // Scalar fallback may clobber all volatile SIMD registers.
                    for (j,reg) in fp_regs.iter().enumerate() {
                        if let Some(r) = reg {
                            let host=j as u8+3;
                            let at=*r as i32*4;
                            dynasm!(a;mov r11,[rsp+40];movd Rx(host),DWORD [r11+at]);
                        }
                    }
                    dynasm!(a;after_fp:);
                }
                continue;
            }
            if matches!(i.op, MovS | AbsS | NegS) {
                dynasm!(a;mov r11,[rsp+40];mov eax,[r11+foff]);
                match i.op {
                    AbsS => dynasm!(a;and eax,0x7fff_ffff),
                    NegS => dynasm!(a;xor eax,i32::MIN),
                    _ => {}
                }
                dynasm!(a;mov [r11+fd],eax);
                continue;
            }
            // Interlocked moves have already checked VU0 at block entry.
            if matches!(i.op, Qmfc2 | Qmtc2) {
                let vf = i.rd as i32 * 16;
                if i.op == Qmtc2 && vf != 0 {
                    dynasm!(a;mov r11,[rsp+48];movdqu xmm0,[rcx+t];movdqu [r11+vf],xmm0);
                } else if i.op == Qmfc2 && d != 0 {
                    dynasm!(a;mov r11,[rsp+48];movdqu xmm0,[r11+vf];movdqu [rcx+d],xmm0);
                }
                continue;
            }
            if i.op == Mtc1 {
                dynasm!(a;mov r11,[rsp+40];mov eax,[rcx+t];mov [r11+foff],eax);
                continue;
            }
            if trapping(i.op) {
                // Commit only the safe prefix. At overflow, return the
                // faulting PC and prefix length for precise interpreter retry.
                if previous != Some(s) { dynasm!(a;mov rax,[rcx+s]); }
                match i.op {
                    Add => dynasm!(a;add eax,[rcx+t]),
                    Dadd => dynasm!(a;add rax,[rcx+t]),
                    Sub => dynasm!(a;sub eax,[rcx+t]),
                    Dsub => dynasm!(a;sub rax,[rcx+t]),
                    Addi => dynasm!(a;add eax,imm),
                    _ => dynasm!(a;add rax,imm),
                }
                let prefix = ((n as i32 + 1) << 16) | 0x4000_0000;
                dynasm!(a;jno >safe;or r9d,prefix;shl r9,32;mov eax,here as i32;or rax,r9;ret;safe:);
                if d != 0 {
                    if matches!(i.op, Add | Sub | Addi) { dynasm!(a;cdqe); }
                    dynasm!(a;mov [rcx+d],rax);
                    cached = Some(d);
                }
                continue;
            }
            if d == 0 {
                continue;
            }
            let (s,t) = if previous == Some(t) && matches!(i.op, Addu | Daddu | And | Or | Xor | Nor) {
                (t,s)
            } else { (s,t) };
            if previous != Some(s) && !matches!(i.op, Lui | Mfc1 | Sll | Srl | Sra |
                Dsll | Dsrl | Dsra | Dsll32 | Dsrl32 | Dsra32) && !packed(i.op) {
                if s == 0 { dynasm!(a;xor eax,eax); }
                else if iop { dynasm!(a;mov eax,[rcx+s]); }
                else { dynasm!(a;mov rax,[rcx+s]); }
            }
            match i.op {
                Mfc1 => dynasm!(a;mov r11,[rsp+40];movsxd rax,DWORD [r11+foff]),
                op if packed(op) => {
                    dynasm!(a;movdqu xmm0,[rcx+s];movdqu xmm1,[rcx+t]);
                    match i.op {
                        Paddw => dynasm!(a;paddd xmm0,xmm1),
                        Psubw => dynasm!(a;psubd xmm0,xmm1),
                        Paddh => dynasm!(a;paddw xmm0,xmm1),
                        Psubh => dynasm!(a;psubw xmm0,xmm1),
                        Paddb => dynasm!(a;paddb xmm0,xmm1),
                        Psubb => dynasm!(a;psubb xmm0,xmm1),
                        Paddsh => dynasm!(a;paddsw xmm0,xmm1),
                        Psubsh => dynasm!(a;psubsw xmm0,xmm1),
                        Paddsb => dynasm!(a;paddsb xmm0,xmm1),
                        Psubsb => dynasm!(a;psubsb xmm0,xmm1),
                        Padduh => dynasm!(a;paddusw xmm0,xmm1),
                        Psubuh => dynasm!(a;psubusw xmm0,xmm1),
                        Paddub => dynasm!(a;paddusb xmm0,xmm1),
                        Psubub => dynasm!(a;psubusb xmm0,xmm1),
                        Pcgtw => dynasm!(a;pcmpgtd xmm0,xmm1),
                        Pcgth => dynasm!(a;pcmpgtw xmm0,xmm1),
                        Pcgtb => dynasm!(a;pcmpgtb xmm0,xmm1),
                        Pceqw => dynasm!(a;pcmpeqd xmm0,xmm1),
                        Pceqh => dynasm!(a;pcmpeqw xmm0,xmm1),
                        Pceqb => dynasm!(a;pcmpeqb xmm0,xmm1),
                        Psllh => dynasm!(a;movdqa xmm0,xmm1;psllw xmm0,shift & 15),
                        Psrlh => dynasm!(a;movdqa xmm0,xmm1;psrlw xmm0,shift & 15),
                        Psrah => dynasm!(a;movdqa xmm0,xmm1;psraw xmm0,shift & 15),
                        Psllw => dynasm!(a;movdqa xmm0,xmm1;pslld xmm0,shift),
                        Psrlw => dynasm!(a;movdqa xmm0,xmm1;psrld xmm0,shift),
                        Psraw => dynasm!(a;movdqa xmm0,xmm1;psrad xmm0,shift),
                        Pcpyh | Pexeh | Prevh | Pexch => {
                            let mask = match i.op { Pcpyh=>0,Pexeh=>0xc6,Prevh=>0x1b,_=>0xd8 } as u8 as i8;
                            dynasm!(a;pshuflw xmm0,xmm1,mask;pshufhw xmm0,xmm0,mask);
                        }
                        Pexew | Pexcw | Prot3w => {
                            let mask = match i.op { Pexew=>0xc6,Pexcw=>0xd8,_=>0xc9 } as u8 as i8;
                            dynasm!(a;pshufd xmm0,xmm1,mask);
                        }
                        Pmaxw => dynasm!(a;pmaxsd xmm0,xmm1),
                        Pminw => dynasm!(a;pminsd xmm0,xmm1),
                        Pextlb => dynasm!(a;punpcklbw xmm1,xmm0;movdqa xmm0,xmm1),
                        Pextlh => dynasm!(a;punpcklwd xmm1,xmm0;movdqa xmm0,xmm1),
                        Pextlw => dynasm!(a;punpckldq xmm1,xmm0;movdqa xmm0,xmm1),
                        Pextub => dynasm!(a;punpckhbw xmm1,xmm0;movdqa xmm0,xmm1),
                        Pextuh => dynasm!(a;punpckhwd xmm1,xmm0;movdqa xmm0,xmm1),
                        Pextuw => dynasm!(a;punpckhdq xmm1,xmm0;movdqa xmm0,xmm1),
                        Pcpyld => dynasm!(a;punpcklqdq xmm1,xmm0;movdqa xmm0,xmm1),
                        Pcpyud => dynasm!(a;punpckhqdq xmm0,xmm1),
                        Pmaxh => dynasm!(a;pmaxsw xmm0,xmm1),
                        Pminh => dynasm!(a;pminsw xmm0,xmm1),
                        Pand => dynasm!(a;pand xmm0,xmm1),
                        Pxor => dynasm!(a;pxor xmm0,xmm1),
                        Pnor => dynasm!(a;por xmm0,xmm1;pcmpeqd xmm1,xmm1;pxor xmm0,xmm1),
                        _ => dynasm!(a;por xmm0,xmm1),
                    }
                    dynasm!(a;movdqu [rcx+d],xmm0);
                    continue;
                }
                Movz => dynasm!(a;cmp QWORD [rcx+t],0;cmovne rax,[rcx+d]),
                Movn => dynasm!(a;cmp QWORD [rcx+t],0;cmove rax,[rcx+d]),
                Dsll => dynasm!(a;mov rax,[rcx+t];shl rax,shift),
                Dsrl => dynasm!(a;mov rax,[rcx+t];shr rax,shift),
                Dsra => dynasm!(a;mov rax,[rcx+t];sar rax,shift),
                Dsll32 => dynasm!(a;mov rax,[rcx+t];shl rax,shift+32),
                Dsrl32 => dynasm!(a;mov rax,[rcx+t];shr rax,shift+32),
                Dsra32 => dynasm!(a;mov rax,[rcx+t];sar rax,shift+32),
                Sllv | Srlv | Srav | Dsllv | Dsrlv | Dsrav => {
                    dynasm!(a;mov r11,rcx;mov ecx,eax);
                    if iop { dynasm!(a;mov eax,[r11+t]); }
                    else { dynasm!(a;mov rax,[r11+t]); }
                    match i.op {
                        Sllv => dynasm!(a;shl eax,cl;cdqe),
                        Srlv => dynasm!(a;shr eax,cl;cdqe),
                        Srav => dynasm!(a;sar eax,cl;cdqe),
                        Dsllv => dynasm!(a;shl rax,cl),
                        Dsrlv => dynasm!(a;shr rax,cl),
                        _ => dynasm!(a;sar rax,cl),
                    }
                    dynasm!(a;mov rcx,r11);
                }
                Sll => dynasm!(a;mov eax,[rcx+t];shl eax,shift;cdqe),
                Srl => dynasm!(a;mov eax,[rcx+t];shr eax,shift;cdqe),
                Sra => dynasm!(a;mov eax,[rcx+t];sar eax,shift;cdqe),
                Or | Xor | Daddu | Dsubu if t == 0 => {},
                Addu | Subu if t == 0 => dynasm!(a;cdqe),
                Addu => dynasm!(a;add eax,[rcx+t];cdqe),
                Subu => dynasm!(a;sub eax,[rcx+t];cdqe),
                Daddu => dynasm!(a;add rax,[rcx+t]),
                Dsubu => dynasm!(a;sub rax,[rcx+t]),
                Addiu => dynasm!(a;add eax,imm;cdqe),
                Daddiu => dynasm!(a;add rax,imm),
                And if iop => dynasm!(a;and eax,[rcx+t]),
                And => dynasm!(a;and rax,[rcx+t]),
                Or if iop => dynasm!(a;or eax,[rcx+t]),
                Or => dynasm!(a;or rax,[rcx+t]),
                Xor if iop => dynasm!(a;xor eax,[rcx+t]),
                Xor => dynasm!(a;xor rax,[rcx+t]),
                Nor if iop => dynasm!(a;or eax,[rcx+t];not eax),
                Nor => dynasm!(a;or rax,[rcx+t];not rax),
                Andi => dynasm!(a;and eax,z),
                Ori => dynasm!(a;or rax,z),
                Xori => dynasm!(a;xor rax,z),
                Lui => dynasm!(a;mov eax,z<<16;cdqe),
                Slt if iop => dynasm!(a;cmp eax,[rcx+t];setl al;movzx eax,al),
                Slt => dynasm!(a;cmp rax,[rcx+t];setl al;movzx eax,al),
                Sltu if iop => dynasm!(a;cmp eax,[rcx+t];setb al;movzx eax,al),
                Sltu => dynasm!(a;cmp rax,[rcx+t];setb al;movzx eax,al),
                Slti if iop => dynasm!(a;cmp eax,imm;setl al;movzx eax,al),
                Slti => dynasm!(a;cmp rax,imm;setl al;movzx eax,al),
                Sltiu if iop => dynasm!(a;cmp eax,imm;setb al;movzx eax,al),
                Sltiu => dynasm!(a;cmp rax,imm;setb al;movzx eax,al),
                _ => return None,
            }
        }
        if d != 0 {
            cached = Some(d);
            if iop {
                if memory(i.op).is_some() {
                    dynasm!(a;mov r11,[rsp+40];mov [r11],eax);
                    let next = *ops.get(n+1)?;
                    if next.rs == i.rt || next.rt == i.rt {
                        // R3000 delay instruction sees the old register.
                        // It can also overwrite the pending result.
                        dependent_load = true;
                        cached = None;
                        if dest(next)? != i.rt {
                            dynasm!(a;movd xmm2,eax);
                            delayed = Some((n+2,d));
                        }
                        continue;
                    }
                }
                dynasm!(a;mov [rcx+d],eax)
            } else {
                dynasm!(a;mov [rcx+d],rax);
            }
        }
    }
    if let Some((_,reg)) = delayed {
        dynasm!(a;movd DWORD [rcx+reg],xmm2);
    }
    if !has_branch {
        let addr = pc.wrapping_add(ops.len() as u32 * 4) as i32;
        dynasm!(a;mov r10d,addr)
    }
    dynasm!(a;dec r9d);
    // A register-only loop with no writes cannot change its condition.
    // Once taken back to the start, consume whole iterations up to the
    // scheduler deadline. Annulled slots still leave via the annul path.
    // RAM polling is also stable when each changed input is overwritten
    // before use. RAM, scratchpad and device clocks stay fixed in a slice.
    let mut defined = 1u32;
    let inert = !dependent_load && repeat && ops.iter().all(|i| {
        if uses_fpu(i.op) || trapping(i.op) || packed(i.op)
            || matches!(i.op, Op::Qmtc2 | Op::Qmfc2 | Op::Lqc2 | Op::Movz | Op::Movn) {
            return false;
        }
        let mut reads = 1u32 << i.rs;
        if memory(i.op).is_none() && i.op != Op::Lui {
            reads |= 1u32 << i.rt;
        }
        // A load only reads the low 32 bits of its base register.
        if memory(i.op).is_some() && loop_base.is_some() { reads = 0; }
        let stable = reads & written & !defined == 0;
        defined |= 1u32 << dest(*i).unwrap();
        stable
    });
    if inert {
        dynasm!(a;cmp r10d,pc as i32;jne >done;xor r9d,r9d;done:);
    } else if repeat {
        dynasm!(a;jz >done;cmp r10d,pc as i32;je <start;done:);
    }
    dynasm!(a;mov eax,r10d;shl r9,32;or rax,r9;ret);
    if ops.iter().any(|i| likely(i.op)) {
        dynasm!(a;annul:;dec r9d;bts r9d,31;mov eax,r10d;shl r9,32;or rax,r9;ret);
    }
    Some(Block {
        timed,
        prefixes: Vec::new(),
        interlock: !upper.is_empty() || ops.iter().any(|i| matches!(i.op, Op::Qmfc2 | Op::Qmtc2) && i.raw & 1 != 0),
        vu: !upper.is_empty() || ops.iter().any(|i| matches!(i.op, Op::Qmfc2 | Op::Qmtc2 | Op::Lqc2 | Op::Sqc2)),
        fpu: ops.iter().any(|i| uses_fpu(i.op)),
        fpu_dependencies: ops.iter().fold(0, |mask, i| mask | match i.op {
            Op::Swc1 => 1 << i.rt,
            Op::Mfc1 => 1 << i.rd,
            op if arithmetic(op) || matches!(op, Op::MovS | Op::AbsS | Op::NegS) =>
                (1 << i.rd) | (1 << i.rt) | (1 << i.sa),
            _ => 0,
        }),
        code: Some(arena.install(a.finalize().ok()?)?),
        words: bytes[..(ops.len()+upper.len()) * 4].to_vec(),
        upper,
        access,
        repeat,
        linked:link.is_some(),
        loop_base,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aruanps2_ee::{EeBus, reg};
    #[test]
    fn allocation_spans_multiple_bases_and_aliasing_stores() {
        let start=0x80004000;
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        c.entry(start).hot=12;
        let words=[0x8c230000,0x8c440004,0x00642821,0xac450008,0x8c260008,0xa0230001,0x94270000];
        for (i,w) in words.iter().enumerate() { b.write32(0x4000+i as u32*4,*w); }
        b.write32(0x4000+words.len() as u32*4,0xc);
        for second in [0x80006000,0x80007000] {
            let mut cpu=Ee::new();
            cpu.jump(start);
            cpu.gpr[1]=0x80006000;
            cpu.gpr[2]=second;
            b.write32(0x6000,0x1234);
            b.write32((second as u32&0xffff)+4,7);
            assert!(c.run(&mut cpu,&mut b,words.len() as u64));
            assert_eq!((cpu.gpr[5],cpu.gpr[6],cpu.gpr[7]),(0x123b,0x123b,0x3434));
        }
    }

    #[test]
    fn native_bus_windows_recheck_each_slice() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        b.iop_ram = vec![0; 2 << 20].into_boxed_slice();
        b.rom[0..4].copy_from_slice(&0x76543210u32.to_le_bytes());
        for (addr,op) in [(0xbfc00000,0x8c220000), (0xbc200000,0x8c220000),
                          (0xb2001000,0xdc220000), (0xb2001002,0x94220000),
                          (0xb000f200,0x8c220000)] {
            b.write32(0x4000,op);
            b.write32(0x4004,0x24430001);
            b.write32(0x4008,0x0000000c); // syscall ends block
            *c.entry(start) = Entry { pc: start, hot: 12, ..Entry::default() };
            for n in [12, 27] {
                b.iop_ram[0]=n;
                let mut fast=Ee::new();
                let mut slow=Ee::new();
                for cpu in [&mut fast,&mut slow] { cpu.jump(start); cpu.gpr[1]=addr; }
                assert!(c.run(&mut fast,&mut b,2));
                slow.step(&mut b);
                slow.step(&mut b);
                assert_eq!(fast.gpr,slow.gpr);
            }
        }
    }

    #[test]
    fn taken_link_chains_to_hot_target_then_requests_one_slow_step() {
        let start=0x80004000;
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        let mut cpu=Ee::new();
        cpu.jump(start);
        cpu.gpr[1]=1;
        for (n,w) in [0x14200004,0x24020007,0x24430001,0x24640002,12,
                      0x24450001,0x24a60001,12].into_iter().enumerate() {
            b.write32(0x4000 + n as u32*4,w);
        }
        c.entry(start).hot=12;
        c.entry(start+20).hot=12;
        assert!(!c.run_slice(&mut cpu,&mut b,8));
        assert_eq!((cpu.pc,cpu.cycles,cpu.gpr[6]),(start+28,4,9));
        assert_eq!(cpu.gpr[3],0);
    }

    #[test]
    fn linked_branch_executes_delay_and_retires_only_selected_path() {
        for taken in [true,false] {
            let mut b = Bus::new();
            let start = 0x80004000;
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut cpu = Ee::new();
            cpu.jump(start);
            cpu.r.gpr[1] = taken as u128;
            for (n,w) in [0x14200004,0x24020007,0x24430001,0x24640002,12].into_iter().enumerate() {
                b.write32(0x4000 + n as u32*4,w);
            }
            assert!(c.run(&mut cpu,&mut b,4));
            assert_eq!(cpu.gpr32(2),7);
            assert_eq!(cpu.gpr32(4),if taken {0} else {10});
            assert_eq!(cpu.cycles,if taken {2} else {4});
            assert_eq!(cpu.pc,start + if taken {20} else {16});
            assert_eq!(c.entry(start).block.as_ref().unwrap().words.len(),16);
        }
    }

    #[test]
    fn linked_memory_respects_branch_and_checks_aliases() {
        for taken in [true,false] {
            let start=0x80004000;
            let mut b=Bus::new();
            let mut c=Cache::new();
            c.enabled=true;
            c.entry(start).hot=12;
            let mut cpu=Ee::new();
            cpu.jump(start);
            cpu.r.gpr[1]=0x80006000;
            b.write32(0x6000,taken as u32);
            for (n,w) in [0x8c220000,0x14400003,0x24030009,0xac230004,12].into_iter().enumerate() {
                b.write32(0x4000+n as u32*4,w);
            }
            assert!(c.run(&mut cpu,&mut b,4));
            assert!(c.entry(start).block.as_ref().unwrap().linked);
            assert_eq!(cpu.gpr32(3),9);
            assert_eq!(b.read32(0x6004),if taken {0} else {9});
            assert_eq!(cpu.cycles,if taken {3} else {4});
            cpu.jump(start);
            cpu.r.gpr[1]=0xa0004000;
            let end=cpu.cycles+4;
            assert!(!c.run(&mut cpu,&mut b,end));
        }
    }

    #[test]
    fn native_translation_matches_fault_checked_path() {
        let cpu = Ee::new();
        for va in [0,0x70000001,0x80000000,0x9fffffff,0xbfc00010,0xffffffff] {
            for store in [true,false] {
                assert_eq!(cpu.native_address(va,store),cpu.block_data_address(va,store));
            }
        }
    }

    #[test]
    fn scalar_allocation_spills_and_aliases_match_interpreter() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        let mut cpu = Ee::new();
        let mut reference = Ee::new();
        let mut seed = 193u32;
        for pass in 0..192 {
            cpu.jump(start);
            reference.jump(start);
            for r in 1..10 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let value = ((seed as u128)<<96) | (seed as i32 as i64 as u64 as u128);
                cpu.r.gpr[r]=value;
                reference.r.gpr[r]=value;
            }
            for n in 0..20 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let rs = (seed%10)<<21;
                let rt = ((seed>>8)%10)<<16;
                let rd = ((seed>>16)%10)<<11;
                let w = match seed>>30 {
                    0 => [9u32,25,12,13,14,10,11][n as usize%7]<<26 | rs | rt | seed&65535,
                    1 => rt | rd | (seed&31)<<6 | [0,2,3,56,58,59,60,62,63][n as usize%9],
                    _ => rs|rt|rd|[33,35,45,47,36,37,38,39,42,43][n as usize%10],
                };
                b.write32(0x4000+n*4,w);
            }
            b.write32(0x4050,12);
            *c.entry(start) = Entry { pc:start,hot:12,block:None };
            let end = cpu.cycles+20;
            assert!(c.run(&mut cpu,&mut b,end));
            for _ in 0..20 { reference.step(&mut b); }
            assert_eq!(cpu.r.gpr,reference.r.gpr,"case {pass}");
        }
    }

    #[test]
    fn live_registers_cross_direct_loads_and_stores() {
        let start=0x80004000;
        let mut c=Cache::new();
        c.enabled=true;
        c.entry(start).hot=12;
        let mut b=Bus::new();
        let mut cpu=Ee::new();
        cpu.jump(start);
        cpu.r.gpr[1]=0x80006000;
        b.write32(0x6000,0x7fff_ffff);
        for (n,op) in [0x8c220000,0x24430001,0xac230004,0x8c240004,0x00822821,0xac250008,12].into_iter().enumerate() {
            b.write32(0x4000+n as u32*4,op);
        }
        assert!(c.run(&mut cpu,&mut b,6));
        assert_eq!(cpu.pc,start+24);
        assert_eq!(cpu.r.gpr[4] as u64,0xffff_ffff_8000_0000);
        assert_eq!(b.read32(0x6008),u32::MAX);
    }

    #[test]
    fn direct_window_checks_page_and_code_alias() {
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        let mut c = Cache::new();
        c.enabled = true;
        let start = 0x80004000;
        c.entry(start).hot=12;
        b.write32(0x4000,0x8c220000);
        b.write32(0x4004,0xac220004);
        b.write32(0x4008,12);
        b.write32(0x6000,0x12345678);
        cpu.jump(start);
        for va in [0x80005ffcu128,0xa0004000] {
            cpu.r.gpr[1]=va;
            assert!(!c.run(&mut cpu,&mut b,2));
            assert_eq!(cpu.pc,start);
        }
        cpu.r.gpr[1]=0xa0006000;
        assert!(c.run(&mut cpu,&mut b,2));
        assert_eq!(b.read32(0x6004),0x12345678);
        assert_eq!(c.entry(start).block.as_ref().unwrap().access.len(),1);
    }

    #[test]
    fn slab_reuse_preserves_live_blocks() {
        let mut a = Arena::default();
        let first = a.install(vec![0xc3; 16384]).unwrap();
        let second = a.install(vec![0xc3]).unwrap();
        assert_ne!(first.slab,second.slab);
        let slot = first.slab;
        drop(first);
        let third = a.install(vec![0xc3;16380]).unwrap();
        assert_eq!(third.slab,slot);
        assert!(a.address(&second).is_some());
        assert!(a.address(&third).is_some());
    }

    #[test]
    fn adjusted_load_base_and_forwarded_result() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        cpu.jump(start);
        cpu.r.gpr[1] = 0x80001000;
        b.write32(0,0x24210004);
        b.write32(4,0x8c220000);
        b.write32(8,0x24430001);
        b.write32(12,0x0000000c);
        b.write32(0x1004,5);
        assert!(c.run(&mut cpu,&mut b,3));
        assert_eq!(cpu.gpr32(3),6);
        assert_eq!(cpu.pc,start+12);
    }

    #[test]
    fn dependent_vector_suffix_matches_interpreter() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut reference = Bus::new();
        let mut cpu = Ee::new();
        let mut check = Ee::new();
        for (e, bus) in [(&mut cpu,&mut b),(&mut check,&mut reference)] {
            e.jump(start);
            e.cop0[reg::STATUS] |= aruanps2_ee::status::CU2;
            bus.vu0.vf[2] = [1f32.to_bits();4];
            bus.write32(0,0x4be21068);
            bus.write32(4,0x4be108ec);
            bus.write32(8,0x0000000c);
        }
        assert!(c.run(&mut cpu,&mut b,2));
        check.step(&mut reference);
        check.step(&mut reference);
        assert!(cpu.cycles>2);
        assert_eq!(cpu.cycles,check.cycles);
        assert_eq!(cpu.pc,check.pc);
        assert_eq!(cpu.cop0,check.cop0);
        assert_eq!(b.vu0.vf,reference.vu0.vf);
    }

    #[test]
    fn poll_reloaded_base_requires_matching_first_address() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        cpu.jump(start);
        cpu.gpr[1] = 0x20000;
        b.write32(0, 0x8c220000); // lw r2,0(r1)
        b.write32(4, 0x1040fffe); // beq r2,zero,start
        b.write32(8, 0x3c010001); // lui r1,1
        b.write32(0x10000, 42);
        assert!(c.run(&mut cpu, &mut b, 90));
        assert_eq!((cpu.pc, cpu.cycles, cpu.gpr[2]), (start + 12, 6, 42));
        cpu.jump(start);
        b.write32(0x10000, 0);
        assert!(c.run(&mut cpu, &mut b, 96));
        assert_eq!((cpu.pc, cpu.cycles), (start, 96));
    }

    #[test]
    fn status_poll_folds_lui_and_observes_next_interrupt() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        cpu.jump(start);
        b.write32(0, 0x3c011001); // lui r1,0x1001
        b.write32(4, 0x8c22f000); // lw r2,-4096(r1)
        b.write32(8, 0x1040fffd);
        b.write32(12, 0);
        assert!(c.run(&mut cpu, &mut b, 128));
        assert_eq!((cpu.pc,cpu.cycles), (start,128));
        b.intc.raise(crate::intc::INT_VBON);
        assert!(c.run(&mut cpu, &mut b, 132));
        assert_eq!((cpu.pc,cpu.gpr[2]), (start+16,4));
    }

    #[test]
    fn ram_poll_rechecks_memory_and_keeps_delay_slot_side_effects() {
        let start = 0x80000000;
        for delay in [0, 0x24630001] {
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut b = Bus::new();
            let mut cpu = Ee::new();
            cpu.jump(start);
            cpu.gpr[1] = 0x80001000;
            b.write32(0, 0x8c220000); // lw r2,0(r1)
            b.write32(4, 0x1040fffe); // beq r2,zero,start
            b.write32(8, delay);
            assert!(c.run(&mut cpu, &mut b, 60));
            assert_eq!((cpu.pc, cpu.cycles), (start, 60));
            assert_eq!(cpu.gpr[3], if delay == 0 { 0 } else { 20 });
            b.write32(0x1000, 1);
            assert!(c.run(&mut cpu, &mut b, 63));
            assert_eq!((cpu.pc, cpu.gpr[2]), (start + 12, 1));
        }
    }

    #[test]
    fn floating_compare_branches_match_interpreter() {
        let start = 0x80000000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        for branch in 0..4 {
            b.write32(0, 0x46020834); // c.lt.s f1,f2
            b.write32(4, 0x45000003 | (branch << 16));
            b.write32(8, 0x24210001);
            for x in [0x80000000, 0xbf800000, 1, 0xff800000] {
                let mut native = Ee::new();
                let mut reference = Ee::new();
                for cpu in [&mut native, &mut reference] {
                    cpu.jump(start);
                    cpu.cop0[reg::STATUS] |= aruanps2_ee::status::CU1;
                    cpu.fpr[1] = x;
                    cpu.fpr[2] = 0;
                }
                *c.entry(start) = Entry { pc: start, hot: 12, ..Entry::default() };
                assert!(c.run(&mut native, &mut b, 3));
                while reference.cycles < native.cycles { reference.step(&mut b); }
                assert_eq!((native.pc, native.fcr31, native.gpr[1]),
                    (reference.pc, reference.fcr31, reference.gpr[1]));
            }
        }
    }

    #[test]
    fn hot_prefix_stops_before_unpaired_branch_and_invalidates() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        b.write32(0, 0x24210001); // addiu r1,r1,1
        b.write32(4, 0x24210001);
        b.write32(8, 0x1000fffd);
        b.write32(12, 0x24210001);
        for _ in 0..90 {
            cpu.jump(start);
            let end = cpu.cycles + 3;
            cpu.gpr[1] = 0;
            if c.run(&mut cpu, &mut b, end) {
                assert_eq!((cpu.pc, cpu.gpr[1]), (start + 8, 2));
            }
        }
        assert_eq!(cpu.gpr[1], 2);
        cpu.jump(start);
        b.write32(0, 0x24210002);
        let end = cpu.cycles + 3;
        assert!(!c.run(&mut cpu, &mut b, end));
    }

    #[test]
    fn timed_ops_preserve_issue_clock_and_hilo_halves() {
        let start=0x80004000;
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        for word in [0x00221818,0x00221819,0x70221818,0x70221819,
                     0x1810,0x1812,0x70001810,0x70001812,0x40034800,0x40036000] {
            b.write32(0x4000,0x24210001);
            b.write32(0x4004,word);
            b.write32(0x4008,0x24640001);
            b.write32(0x400c,0x0000000c);
            *c.entry(start)=Entry{pc:start,hot:12,..Default::default()};
            let (mut fast,mut slow)=(Ee::new(),Ee::new());
            for e in [&mut fast,&mut slow] {
                e.jump(start);
                e.gpr[1]=0x80000003;
                e.gpr[2]=0xffffffff;
                e.gpr[3]=u128::MAX;
                e.hi=0x1234_5678_9abc_def0_fedc_ba98_7654_3210;
                e.lo=!e.hi;
            }
            assert!(c.run(&mut fast,&mut b,3));
            for _ in 0..3 { slow.step(&mut b); }
            assert_eq!(fast.gpr,slow.gpr,"{word:x}");
            assert_eq!((fast.hi,fast.lo,fast.pc,fast.cycles),(slow.hi,slow.lo,slow.pc,slow.cycles));
            b.write32(0x400c,0x2812|(word&0x70000000));
            assert_eq!(fast.step(&mut b),slow.step(&mut b));
            assert_eq!(fast.gpr,slow.gpr);
        }
    }

    #[test]
    fn countdown_stops_on_zero_or_timer_and_preserves_high_half() {
        let start=0x80000000;
        let mut b=Bus::new();
        b.write32(0,0x2421ffff);
        b.write32(4,0x1420fffe);
        b.write32(8,0);
        b.write32(12,0x0000000c);
        let mut c=Cache::new();
        c.enabled=true;
        c.entry(start).hot=12;
        for (initial,expected,cycles,next) in [(0,-4,12,0),(1,0,3,12),(4,0,12,12),(5,1,12,0)] {
            let mut cpu=Ee::new();
            cpu.jump(start);
            cpu.gpr[1]=(9u128<<64)|initial;
            cpu.cop0[reg::COMPARE]=cpu.cop0[reg::COUNT].wrapping_add(12);
            assert!(c.run(&mut cpu,&mut b,100));
            assert_eq!(cpu.gpr[1],(9u128<<64)|(expected as i64 as u64 as u128));
            assert_eq!((cpu.cycles,cpu.pc),(cycles,start+next));
        }
    }

    #[test]
    fn idle_loop_respects_budget_and_code_changes() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        cpu.jump(start);
        b.write32(24, 0x1000fff9);
        assert!(c.run(&mut cpu, &mut b, 127));
        assert_eq!((cpu.pc, cpu.cycles), (start, 120));
        b.write32(28, 0x24210001);
        assert!(!c.run(&mut cpu, &mut b, 256));
    }

    #[test]
    fn signed_overflow_retries_only_the_faulting_instruction() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        cpu.jump(start);
        cpu.gpr[1] = 0x7fffffff;
        b.write32(0, 0x24420001);
        b.write32(4, 0x20210001);
        b.write32(8, 0x24630001);
        b.write32(12, 0x0000000c);
        assert!(c.run(&mut cpu, &mut b, 3));
        assert_eq!((cpu.pc, cpu.cycles), (start + 4, 1));
        assert_eq!((cpu.gpr[1],cpu.gpr[2],cpu.gpr[3]), (0x7fffffff,1,0));
        cpu.step(&mut b);
        assert_eq!((cpu.cop0[reg::CAUSE] >> 2) & 31, 12);
    }

    #[test]
    fn packed_arithmetic_matches_interpreter() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        let mut b = Bus::new();
        b.write32(8, 0x0000000c);
        let mut tested = 0;
        for funct in [8, 9, 40, 41,0x34,0x36,0x37,0x3c,0x3e,0x3f] {
            for sa in 0..32 {
                let raw = 0x70221800 | (sa << 6) | funct;
                if !packed(decode(raw).op) { continue; }
                b.write32(0, raw);
                *c.entry(start) = Entry { pc: start, hot: 12, ..Default::default() };
                let mut cpu = Ee::new();
                let mut check = Ee::new();
                for e in [&mut cpu, &mut check] {
                    e.jump(start);
                    e.gpr[1] = 0x80007fff0000ffff7f0080ff12345678;
                    e.gpr[2] = 0xffff0001000100017f0080ff87654321;
                }
                assert!(c.run(&mut cpu, &mut b, 2));
                check.step(&mut b);
                check.step(&mut b);
                assert_eq!(cpu.gpr, check.gpr, "{raw:08x}");
                tested += 1;
            }
        }
        assert_eq!(tested, 34 + 7 + 6*32 + 2 * std::is_x86_feature_detected!("sse4.1") as usize);
    }

    #[test]
    fn idle_arena_reuses_translations_and_rejects_replaced_code() {
        static TEST: Pool=Pool::new(None);
        let mut b=Bus::new();
        let mut cpu=Ee::new();
        let start=0x80000000;
        for i in 0..8 {
            let pc=start+i*0x8004;
            b.write32(pc-start,0x24020001);
            b.write32(pc-start+4,0x24420001);
            b.write32(pc-start+8,12);
        }
        let mut c=Cache::lease(&TEST);
        c.enabled=true;
        for i in 0..8 {
            let pc=start+i*0x8004;
            cpu.jump(pc);
            c.entry(pc).hot=12;
            let end=cpu.cycles+2;
            assert!(c.run(&mut cpu,&mut b,end));
        }
        assert_eq!(c.spill.len(),4);
        assert!(Cache::lease(&TEST).arena.slabs.is_empty());
        drop(c);
        let mut next=Cache::lease(&TEST);
        next.stats=Some(Stats::default());
        for i in 0..8 {
            cpu.jump(start+i*0x8004);
            let end=cpu.cycles+2;
            assert!(next.run(&mut cpu,&mut b,end));
            assert_eq!(cpu.gpr32(2),2);
        }
        assert_eq!(next.stats.as_ref().unwrap().compiled,0);
        cpu.jump(start);
        b.write32(0,0x24020005);
        let end=cpu.cycles+2;
        assert!(!next.run(&mut cpu,&mut b,end));
        assert_eq!(cpu.pc,start);
    }

    #[test]
    fn colliding_hot_blocks_survive_alternating_execution() {
        let mut cache = Cache::new();
        // Both shifted components of the hash change by the same bits.
        let pcs = [0x80000000, 0x80008004, 0x80010008, 0x8001800c];
        for (i, &pc) in pcs.iter().enumerate() {
            cache.entry(pc).hot = 12 + i as u8;
        }
        for (i, &pc) in pcs.iter().enumerate() {
            assert_eq!(cache.entry(pc).hot, 12 + i as u8);
        }
    }

    #[test]
    fn branch_and_delay_respect_compare_and_code_changes() {
        let mut c = Cache::new();
        c.enabled = true;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        let mut check = Ee::new();
        let start = 0x80000000;
        for e in [&mut cpu, &mut check] {
            e.jump(start);
            e.gpr[1] = 100;
            e.cop0[reg::COMPARE] = 69;
            e.cop0[reg::WIRED] = 4;
        }
        // addiu r1,-1; bne r1,r0,start; addiu r2,2
        for (i, w) in [0x2421ffff, 0x1420fffe, 0x24420002].into_iter().enumerate() {
            b.write32(i as u32 * 4, w)
        }
        let mut blocks = 0;
        while cpu.cycles < 150 {
            if c.run(&mut cpu, &mut b, 150) {
                blocks += 1
            } else {
                cpu.step(&mut b);
            }
            while check.cycles < cpu.cycles {
                check.step(&mut b);
            }
            assert_eq!(cpu.gpr, check.gpr);
            assert_eq!(cpu.cop0, check.cop0);
            assert_eq!(cpu.pc, check.pc);
        }
        assert!(blocks > 0);
        b.write32(0, 0x2421fffe);
        assert!(!c.run(&mut cpu, &mut b, 300));
    }
    #[test]
    fn chained_blocks_share_a_compare_deadline() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        c.entry(start + 8).hot = 12;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        cpu.jump(start);
        cpu.cop0[reg::COMPARE] = 4;
        // Two pairs of branch and delay slot, then back to the start.
        for (i, w) in [0x10000001, 0x24210001, 0x1000fffd, 0x24420002].into_iter().enumerate() {
            b.write32(i as u32 * 4, w);
        }
        assert!(c.run(&mut cpu, &mut b, 64));
        assert_eq!((cpu.cycles, cpu.pc, cpu.gpr[1], cpu.gpr[2]), (4, start, 1, 2));
        // A modified second block must leave its replacement to the interpreter.
        b.write32(12, 0x24420003);
        assert!(c.run(&mut cpu, &mut b, 64));
        assert_eq!((cpu.cycles, cpu.pc, cpu.gpr[2]), (6, start + 8, 2));
    }

    #[test]
    fn likely_branches_retire_only_executed_slots() {
        for taken in [false, true] {
            let start = 0x80000000;
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut b = Bus::new();
            let mut cpu = Ee::new();
            cpu.jump(start);
            cpu.gpr[1] = u128::from(taken);
            b.write32(0, 0x54200002); // bnel r1,r0,+2
            b.write32(4, 0x24420001); // addiu r2,1
            assert!(c.run(&mut cpu, &mut b, 2));
            assert_eq!(cpu.pc, start + if taken { 12 } else { 8 });
            assert_eq!(cpu.gpr[2], u128::from(taken));
            assert_eq!(cpu.cycles, if taken { 2 } else { 1 });
        }
    }

    #[test]
    fn coprocessor_moves_and_packed_logic_match_interpreter() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        let mut check = Ee::new();
        for e in [&mut cpu, &mut check] {
            e.jump(start);
            e.gpr[1] = 0x80001000;
        }
        let words = [
            0xc4220000, // lwc1 f2,0(r1)
            0x44031000, // mfc1 r3,f2
            0x44832000, // mtc1 r3,f4
            0xd8250000, // lqc2 vf5,0(r1)
            0x48262800, // qmfc2 r6,vf5
            0x70663ca9, // por r7,r3,r6
            0x48a74000, // qmtc2 r7,vf8
            0xf8280010, // sqc2 vf8,16(r1)
            0xe4240020, // swc1 f4,32(r1)
        ];
        for (i, w) in words.iter().enumerate() {
            b.write32(i as u32 * 4, *w);
        }
        let value = 0x123456789abcdef00123456780001234;
        b.write128(0x1000, value);
        assert!(!c.run(&mut cpu, &mut b, 100));
        for e in [&mut cpu, &mut check] {
            e.cop0[reg::STATUS] |= aruanps2_ee::status::CU1 | aruanps2_ee::status::CU2;
        }
        assert!(c.run(&mut cpu, &mut b, 100));
        assert_eq!(b.read128(0x1010), value | 0xffffffff80001234);
        assert_eq!(b.read32(0x1020), 0x80001234);
        let vf = b.vu0.vf;
        b.vu0.vf[5] = [0; 4];
        b.vu0.vf[8] = [0; 4];
        for _ in words {
            check.step(&mut b);
        }
        assert_eq!(cpu.gpr, check.gpr);
        assert_eq!(cpu.fpr, check.fpr);
        assert_eq!(vf, b.vu0.vf);
        assert_eq!(cpu.pc, check.pc);
        assert_eq!(cpu.cycles, check.cycles);
    }

    #[test]
    fn quadwords_shifts_and_conditional_moves_match_interpreter() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        let mut check = Ee::new();
        for e in [&mut cpu, &mut check] {
            e.jump(start);
            e.gpr[1] = 0x80001007;
            e.gpr[3] = 37;
            e.gpr[4] = 1 << 112;
        }
        let words = [
            0x78220000, // lq r2,0(r1)
            0x00622004, // sllv r4,r2,r3
            0x00622817, // dsrav r5,r2,r3
            0x0002307c, // dsll32 r6,r2,1
            0x0043380b, // movn r7,r2,r3
            0x0043400a, // movz r8,r2,r3
            0x7c220010, // sq r2,16(r1)
        ];
        for (i, w) in words.iter().enumerate() {
            b.write32(i as u32 * 4, *w);
        }
        for i in 0..4 {
            b.write32(0x1000 + i * 4, 0x89abcdef + i);
        }
        assert!(c.run(&mut cpu, &mut b, 100));
        for i in 0..4 {
            assert_eq!(b.read32(0x1010 + i * 4), 0x89abcdef + i);
        }
        for _ in words {
            check.step(&mut b);
        }
        assert_eq!(cpu.gpr, check.gpr);
        assert_eq!(cpu.pc, check.pc);
        assert_eq!(cpu.cycles, check.cycles);
    }
    #[test]
    fn native_memory_access_checks_alignment_and_preserves_high_lanes() {
        let mut c = Cache::new();
        c.enabled = true;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        b.write32(0, 0x8c220000);
        b.write32(4, 0x24420001);
        b.write32(8, 0xac220004);
        b.write32(0x1000, 0x7fffffff);
        cpu.gpr[1] = 0x80001000;
        cpu.gpr[2] = 1 << 112;
        for _ in 0..14 {
            cpu.jump(0x80000000);
            c.run(&mut cpu, &mut b, 100);
        }
        assert_eq!(cpu.gpr[2], (1 << 112) | 0xffffffff80000000);
        assert_eq!(b.read32(0x1004), 0x80000000);
        cpu.jump(0x80000000);
        cpu.gpr[1] += 1;
        assert!(!c.run(&mut cpu, &mut b, 100));
        cpu.gpr[1] = 0xb0002000;
        assert!(!c.run(&mut cpu, &mut b, 100));
    }
    #[test]
    fn native_fpu_rounding_dependencies_and_escape() {
        let start = 0x80004000;
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        c.entry(start).hot=12;
        let mut cpu=Ee::new();
        let mut other=Ee::new();
        for (n,(op,s,t,d)) in [(2,1,2,3),(0,3,2,4),(24,4,3,0),(28,3,4,5),
            (1,5,4,5),(29,5,6,7),(30,7,5,0),(31,1,3,0)].into_iter().enumerate() {
            b.write32(0x4000+n as u32*4,0x46000000 | t<<16 | s<<11 | d<<6 | op);
        }
        b.write32(0x4020,12);
        for value in [0x3f800001,0x80000000,0x7fffffff,0x3eaaabcd,1,0xc0123456] {
            for e in [&mut cpu,&mut other] {
                e.jump(start);
                e.cop0[reg::STATUS] |= aruanps2_ee::status::CU1;
                e.fpr[1]=value;
                e.fpr[2]=0xbfaaaaab;
                e.fpr[6]=0x7fffffff;
            }
            let end=cpu.cycles+8;
            assert!(c.run(&mut cpu,&mut b,end));
            for _ in 0..8 { other.step(&mut b); }
            assert_eq!((cpu.fpr,cpu.acc,cpu.fcr31),(other.fpr,other.acc,other.fcr31));
        }
    }

    #[test]
    fn scalar_paths_match_ee_flags_and_accumulator() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        let mut b = Bus::new();
        let mut cpu = Ee::new();
        let mut check = Ee::new();
        for e in [&mut cpu, &mut check] {
            e.jump(start);
            e.cop0[reg::STATUS] |= aruanps2_ee::status::CU1;
            e.fpr[1] = 0x7fffffff;
            e.fpr[2] = 0x40000000;
        }
        let ops = [0,1,2,24,25,26,28,29,30,31,32,36,40,41];
        for (n,fun) in ops.into_iter().enumerate() {
            let raw = (if fun == 32 { 0x46800800 } else { 0x46020800 }) |
                ((n as u32 + 3) << 6) | fun;
            assert!(arithmetic(decode(raw).op));
            b.write32(n as u32 * 4,raw);
        }
        b.write32(ops.len() as u32 * 4, 12);
        c.entry(start).hot = 12;
        assert!(c.run(&mut cpu, &mut b, ops.len() as u64));
        for _ in ops { check.step(&mut b); }
        assert_eq!(cpu.fpr,check.fpr);
        assert_eq!((cpu.acc,cpu.fcr31,cpu.pc),(check.acc,check.fcr31,check.pc));
    }

    #[test]
    fn iop_memory_checks_delay_and_aliases() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 32;
        let mut cpu = aruanps2_iop::Iop::new();
        cpu.jump_to(start);
        cpu.gpr[1] = 0x1000;
        let mut ram = vec![0u8; 8192];
        for (i,w) in [0x8c220000u32, 0, 0xac220004, 0x0000000c].into_iter().enumerate() {
            ram[i*4..i*4+4].copy_from_slice(&w.to_le_bytes());
        }
        ram[4096] = 42;
        assert!(c.iop_run(&mut cpu, &mut ram, &[], 3));
        assert_eq!((cpu.gpr[2], cpu.load_reg, cpu.load_val, ram[4100]), (42,0,42,42));
        cpu.jump_to(start);
        cpu.gpr[1] = 0x80200000;
        assert!(!c.iop_run(&mut cpu, &mut ram, &[], 6));
        ram[4..8].copy_from_slice(&0x24430001u32.to_le_bytes());
        for target in [2,3] {
            ram[4..8].copy_from_slice(&(0x24400001u32 | target << 16).to_le_bytes());
            cpu.jump_to(start);
            cpu.gpr[1] = 0x1000;
            cpu.gpr[2] = 10;
            c.entry(start).block = None;
            let end = cpu.cycles + 3;
            assert!(c.iop_run(&mut cpu,&mut ram,&[],end));
            assert_eq!(cpu.gpr[target as usize],11);
            assert_eq!(ram[4100], if target == 2 {11} else {42});
        }
    }

    #[test]
    fn iop_loop_keeps_32bit_wrap_and_waits_for_pending_load() {
        let mut c = Cache::new();
        c.enabled = true;
        let mut cpu = aruanps2_iop::Iop::new();
        cpu.jump_to(0x80000000);
        cpu.gpr[1] = 8;
        cpu.gpr[2] = u32::MAX;
        let mut ram = vec![0; 4096];
        for (i, w) in [0x2421ffffu32, 0x1420fffe, 0x24420002]
            .into_iter()
            .enumerate()
        {
            ram[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes())
        }
        for _ in 0..32 {
            assert!(!c.iop_run(&mut cpu, &mut ram, &[], 50))
        }
        cpu.load_reg = 1;
        assert!(!c.iop_run(&mut cpu, &mut ram, &[], 50));
        cpu.load_reg = 0;
        assert!(c.iop_run(&mut cpu, &mut ram, &[], 50));
        assert_eq!((cpu.pc, cpu.cycles, cpu.gpr[2]), (0x8000000c, 24, 15));
    }
}
